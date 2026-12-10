"""Train the hangman transformer on Modal (H100), logging to W&B.

Changes vs. the notebook model (70.40% oos / 70.09% test_dictionary):
  1. Wrong guesses are a model input (27-dim multi-hot projected into every position).
  2. Training states are simulated games, generated on the GPU each step: words are
     sampled uniformly (not 2^n_unique masks per word), letters are guessed in a noisy
     frequency order, and we stop at a random point before the game ends.
  3. Per-position CE loss only on hidden ('_') positions, plus a pooled multi-label
     head predicting "which unguessed letters are in the word" (BCE).
  Plus dropout, and checkpoint selection by validation win rate.

Run:  MODAL_PROFILE=videh uvx modal run --detach modal_train.py [--steps N --name NAME]
"""

import modal

REPO = "/Users/cweill/github/cweill/transformer-hangman-solver/"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.7.1", "wandb", "numpy<2")
    .add_local_file(REPO + "training_dictionary.txt", "/data/training_dictionary.txt")
    .add_local_file(REPO + "test_dictionary.txt", "/data/test_dictionary.txt")
)
app = modal.App("hangman-train", image=image)
runs = modal.Volume.from_name("hangman-runs", create_if_missing=True)

H100_BF16_PEAK_FLOPS = 989.5e12  # dense


@app.function(
    gpu="H100",
    timeout=4 * 3600,
    secrets=[modal.Secret.from_name("cweill-wandb")],
    volumes={"/runs": runs},
)
def train(
    name: str = "gamestate_v1",
    steps: int = 12000,
    batch_size: int = 4096,
    n_layer: int = 8,
    n_head: int = 8,
    n_embd: int = 512,
    dropout: float = 0.1,
    max_lr: float = 6e-4,
    weight_decay: float = 0.1,
    warmup: int = 200,
    set_loss_weight: float = 1.0,
    eval_every: int = 1000,
    log_every: int = 50,
    seed: int = 0,
):
    cfg = dict(locals())  # hyperparameters only; must precede imports
    import math, os, random, time
    import torch, torch.nn as nn, torch.nn.functional as F
    import wandb

    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    T = 25  # block size, same as notebook

    # ---------------- data: same split as the notebook ----------------
    words = open("/data/training_dictionary.txt").read().splitlines()
    random.seed(42)
    random.shuffle(words)
    vocab = [".", "_"] + sorted(set("".join(words)))  # '.', '_', '-', a..z  (29)
    assert len(vocab) == 29
    stoi = {c: i for i, c in enumerate(vocab)}
    NL = 27  # guessable chars: '-', a..z  -> letter index = char_id - 2
    train_words = words[:-6000]
    oos_words = words[-6000:-3000]  # notebook's "out of sample" split
    val_words = words[-3000:]  # checkpoint selection
    test_words = [
        w
        for w in open("/data/test_dictionary.txt").read().splitlines()
        if 0 < len(w) <= T and set(w) <= set(vocab[2:])
    ]

    def encode(ws):
        x = torch.zeros(len(ws), T, dtype=torch.long)
        for i, w in enumerate(ws):
            x[i, : len(w)] = torch.tensor([stoi[c] for c in w])
        x = x.to(dev)
        pres = torch.zeros(len(ws), NL, dtype=torch.bool, device=dev)
        lt = (x - 2).clamp(min=0)
        pres.scatter_(1, lt, x >= 2)
        return x, pres

    tr_x, tr_pres = encode(train_words)
    # letter prior for the simulated guesser: fraction of training words containing it
    logf = (tr_pres.float().mean(0) + 1e-4).log()

    def make_batch(x_all, pres_all, B, gen=None):
        idx = torch.randint(len(x_all), (B,), device=dev, generator=gen)
        w, pres = x_all[idx], pres_all[idx]
        # noisy frequency-ordered guessing: scale ~ U(0.3, 3) spans near-greedy .. near-random
        u = torch.rand(B, NL, device=dev, generator=gen).clamp(1e-9, 1 - 1e-9)
        scale = 0.3 + 2.7 * torch.rand(B, 1, device=dev, generator=gen)
        order = torch.argsort(
            logf[None] + scale * -torch.log(-torch.log(u)), dim=1, descending=True
        )
        pres_o = pres.gather(1, order)
        z = torch.zeros(B, 1, dtype=torch.long, device=dev)
        miss_t = torch.cat(
            [z, (~pres_o).long().cumsum(1)], 1
        )  # after t guesses, t=0..27
        hit_t = torch.cat([z, pres_o.long().cumsum(1)], 1)
        alive = (miss_t < 6) & (hit_t < pres.sum(1, keepdim=True))  # prefix of states
        n_alive = alive.sum(1)
        t = (torch.rand(B, device=dev, generator=gen) * n_alive).long()
        guessed_o = torch.arange(NL, device=dev)[None] < t[:, None]
        guessed = torch.zeros_like(pres).scatter(1, order, guessed_o)
        return state_tensors(w, pres, guessed)

    def state_tensors(w, pres, guessed):
        lt = (w - 2).clamp(min=0)
        revealed = guessed.gather(1, lt) & (w >= 2)
        x = torch.where(w == 0, 0, torch.where(revealed, w, 1))
        wrong = (guessed & ~pres).float()
        set_target = (pres & ~guessed).float()
        return x, wrong, guessed, w, set_target

    # ---------------- model ----------------
    class Attn(nn.Module):
        def __init__(s):
            super().__init__()
            s.c_attn = nn.Linear(n_embd, 3 * n_embd)
            s.c_proj = nn.Linear(n_embd, n_embd)
            s.drop = nn.Dropout(dropout)

        def forward(s, x):
            b, t, c = x.shape
            q, k, v = s.c_attn(x).split(c, 2)
            q, k, v = [
                z.view(b, t, n_head, c // n_head).transpose(1, 2) for z in (q, k, v)
            ]
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout if s.training else 0.0
            )
            return s.drop(s.c_proj(y.transpose(1, 2).reshape(b, t, c)))

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.ln_1, s.ln_2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
            s.attn = Attn()
            s.mlp = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.GELU(approximate="tanh"),
                nn.Linear(4 * n_embd, n_embd),
                nn.Dropout(dropout),
            )

        def forward(s, x):
            x = x + s.attn(s.ln_1(x))
            return x + s.mlp(s.ln_2(x))

    class HangmanNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.wte = nn.Embedding(29, n_embd)
            s.wpe = nn.Embedding(T, n_embd)
            s.wrong_proj = nn.Linear(NL, n_embd, bias=False)
            s.drop = nn.Dropout(dropout)
            s.h = nn.ModuleList([Block() for _ in range(n_layer)])
            s.ln_f = nn.LayerNorm(n_embd)
            s.lm_head = nn.Linear(n_embd, 29, bias=False)
            s.lm_head.weight = s.wte.weight
            s.set_head = nn.Linear(n_embd, NL)
            s.apply(s._init)

        def _init(s, m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

        def forward(s, x, wrong):
            pos = torch.arange(x.shape[1], device=x.device)
            h = s.wte(x) + s.wpe(pos) + s.wrong_proj(wrong)[:, None, :]
            h = s.drop(h)
            for blk in s.h:
                h = blk(h)
            h = s.ln_f(h)
            logits = s.lm_head(h)  # (B,T,29)
            nonpad = (x != 0).unsqueeze(-1).float()
            pooled = (h * nonpad).sum(1) / nonpad.sum(1).clamp(min=1)
            return logits, s.set_head(pooled)  # (B,NL)

    model = HangmanNet().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    n_params_noemb = n_params - model.wpe.weight.numel()
    # PaLM-style FLOPs/token: 6N + 12*L*E*T (attention). Counted over all T positions.
    flops_per_token = 6 * n_params_noemb + 12 * n_layer * n_embd * T
    cmodel = torch.compile(model)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
        ],
        lr=max_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    def lr_at(it):
        if it < warmup:
            return max_lr * (it + 1) / warmup
        r = min(1.0, (it - warmup) / max(1, steps - warmup))
        return 0.1 * max_lr + 0.5 * (1 + math.cos(math.pi * r)) * 0.9 * max_lr

    def losses(m, x, wrong, guessed, w, set_target):
        logits, set_logits = m(x, wrong)
        hidden = x == 1
        ce = F.cross_entropy(logits[hidden].float(), w[hidden])
        bce = F.binary_cross_entropy_with_logits(
            set_logits.float(), set_target, reduction="none"
        )
        bce = (bce * (~guessed)).sum() / (~guessed).sum()
        return ce, bce

    # ---------------- vectorized hangman evaluation ----------------
    @torch.no_grad()
    def winrate(ws, rules=("mean", "pos", "set"), chunk=4096):
        model.eval()
        w_all, pres_all = encode(ws)
        out = {}
        for rule in rules:
            wins = 0
            for i in range(0, len(ws), chunk):
                w, pres = w_all[i : i + chunk], pres_all[i : i + chunk]
                n = len(w)
                guessed = torch.zeros_like(pres)
                misses = torch.zeros(n, dtype=torch.long, device=dev)
                done = torch.zeros(n, dtype=torch.bool, device=dev)
                won = torch.zeros(n, dtype=torch.bool, device=dev)
                for _ in range(NL):
                    if done.all():
                        break
                    x, wrong, _, _, _ = state_tensors(w, pres, guessed)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, set_logits = model(x, wrong)
                    p = logits.float().softmax(-1)[..., 2:]  # (n,T,NL) letter probs
                    hid = (x == 1).unsqueeze(-1).float()
                    if rule == "mean":
                        score = (p * hid).sum(1) / hid.sum(1).clamp(min=1)
                    elif rule == "pos":  # P(letter appears in >=1 hidden slot)
                        score = 1 - torch.exp(
                            (torch.log1p(-p.clamp(max=1 - 1e-6)) * hid).sum(1)
                        )
                    else:
                        score = set_logits.float()
                    score = score.masked_fill(guessed, -float("inf"))
                    g = score.argmax(1)
                    act = ~done
                    guessed[act, g[act]] = True
                    hit = pres.gather(1, g[:, None]).squeeze(1)
                    misses += (act & ~hit).long()
                    solved = (pres & ~guessed).sum(1) == 0
                    won |= act & solved & (misses < 6)
                    done |= solved | (misses >= 6)
                wins += won.sum().item()
            out[rule] = wins / len(ws)
        model.train()
        return out

    # fixed validation batch of simulated states
    va_x, va_pres = encode(val_words)
    vgen = torch.Generator(device=dev).manual_seed(1234)
    val_batch = make_batch(va_x, va_pres, 8192, gen=vgen)

    run = wandb.init(
        project="transformer-hangman-solver", name=name, config=cfg, job_type="train"
    )
    run.summary["n_params"] = n_params
    run.summary["flops_per_token"] = flops_per_token
    print("W&B:", run.url, "| params:", f"{n_params:,}", flush=True)

    os.makedirs(f"/runs/{name}", exist_ok=True)
    best, best_step = -1.0, -1
    t_last, step_last = None, 0
    torch.cuda.synchronize()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vce, vbce = losses(model, *val_batch)
            wr = winrate(val_words)
            score = max(wr["pos"], wr["set"])
            log = {
                "val/ce": vce.item(),
                "val/bce": vbce.item(),
                **{f"val/win_{k}": v for k, v in wr.items()},
            }
            if score > best:
                best, best_step = score, step
                torch.save(model.state_dict(), f"/runs/{name}/best.pt")
            log["val/best_win"] = best
            wandb.log(log, step=step)
            print(f"step {step} | {log}", flush=True)
            model.train()
            torch.cuda.synchronize()
            t_last, step_last = time.time(), step
            if step == steps:
                break

        lr = lr_at(step)
        for gp in opt.param_groups:
            gp["lr"] = lr
        batch = make_batch(tr_x, tr_pres, batch_size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ce, bce = losses(cmodel, *batch)
            loss = ce + set_loss_weight * bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % log_every == 0:
            torch.cuda.synchronize()
            now = time.time()
            dt = (now - t_last) / (step + 1 - step_last)  # s/step, excludes eval time
            t_last, step_last = now, step + 1
            tok_s = batch_size * T / dt
            hidden_frac = (batch[0] == 1).float().mean().item()
            wandb.log(
                {
                    "train/loss": loss.item(),
                    "train/ce": ce.item(),
                    "train/bce": bce.item(),
                    "train/lr": lr,
                    "train/grad_norm": norm.item(),
                    "perf/tokens_per_s": tok_s,
                    "perf/hidden_tokens_per_s": tok_s * hidden_frac,
                    "perf/examples_per_s": batch_size / dt,
                    "perf/ms_per_step": dt * 1000,
                    "perf/mfu": flops_per_token * tok_s / H100_BF16_PEAK_FLOPS,
                },
                step=step + 1,
            )

    torch.save(model.state_dict(), f"/runs/{name}/final.pt")
    model.load_state_dict(torch.load(f"/runs/{name}/best.pt"))
    final = {
        "best_step": best_step,
        **{f"oos/win_{k}": v for k, v in winrate(oos_words).items()},
        **{f"test/win_{k}": v for k, v in winrate(test_words).items()},
        "n_test": len(test_words),
    }
    for k, v in final.items():
        run.summary[k] = v
    print("FINAL", final, flush=True)
    runs.commit()
    url = run.url
    run.finish()
    return {"url": url, **final}


@app.local_entrypoint()
def main(name: str = "gamestate_v1", steps: int = 12000, eval_every: int = 1000):
    print("RESULT", train.remote(name=name, steps=steps, eval_every=eval_every))
