"""Train the hangman transformer on Modal (H100), logging to W&B.

Changes vs. the notebook model (70.40% oos / 70.09% test_dictionary):
  1. Wrong guesses are a model input (27-dim multi-hot projected into every position).
  2. Training states are simulated games, generated on the GPU each step: words are
     sampled uniformly (not 2^n_unique masks per word), letters are guessed in a noisy
     frequency order, and we stop at a random point before the game ends.
  3. Per-position CE loss only on hidden ('_') positions, plus a pooled multi-label
     head predicting "which unguessed letters are in the word" (BCE).
  Plus dropout, and checkpoint selection by validation win rate.
  Training packs several words per row (attention blocked between words) to avoid
  computing on padding; --pack False gives one word per row padded to 25.

Run:  MODAL_PROFILE=videh uvx modal run --detach modal_train.py [--steps N --name NAME]
"""

import modal

REPO = "/Users/cweill/github/cweill/transformer-hangman-solver/"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.7.1", "wandb", "numpy<2", "numba")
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
    pack: bool = True,  # pack several words per row (attention blocked between words)
    pack_len: int = 32,  # row length when packing
    pack_slack: float = 0.06,  # spare rows beyond the expected need
    init_from: str = "",  # checkpoint path on the runs volume to start from
    onpolicy_frac: float = 0.0,  # share of each batch drawn from the model's own games
    rollout_every: int = 500,  # steps between refreshing the self-play buffer
    rollout_games: int = 65536,  # games played per refresh
    explore_eps: float = 0.1,  # chance per turn of a random unguessed letter in self-play
    grpo: bool = False,  # GRPO fine-tuning on win/loss instead of supervised training
    grpo_words: int = 512,  # distinct words per step
    grpo_group: int = 8,  # sampled games per word (the GRPO group)
    grpo_states: int = 16384,  # decision states per update (packed like a batch)
    grpo_beta: float = 0.02,  # weight of exact KL(policy || initial policy)
    grpo_temp: float = 1.0,  # policy temperature over the "mean" letter scores
    grpo_eval_reps: int = 4,  # sampled games per validation word
    grpo_ent: float = 0.0,  # entropy bonus weight (stops reward rising by sharpening)
    grpo_const_lr: bool = False,  # hold max_lr after warmup instead of cosine decay
    grpo_pack_rollout: bool = False,  # pack + compile rollouts (~15% faster per step,
    # but ~6 min of compiling up front: only worth it on long runs)
    ensemble: str = "",  # eval only: ';'-separated groups of ','-separated checkpoints
):
    cfg = dict(locals())  # hyperparameters only; must precede imports
    if grpo:
        batch_size = grpo_states  # the packing grid is sized for one update's states
        # states are drawn in proportion to game length, which favours longer words
        # than the uniform mean the grid is sized for: give the grid more spare rows
        pack_slack = max(pack_slack, 0.12)
    import math, os, random, time
    import numba
    import numpy as np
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

    # Packing: each step draws batch_size words uniformly (as before), then packs them
    # best-fit-decreasing into a fixed grid of R rows x P slots. Attention is blocked
    # between words, positions restart at 0 for each word, and the wrong-guess vector
    # and set head are per word, so each word is computed exactly as if it had its own
    # row (up to bf16 numerics). Removes ~60% padding while keeping GPU calls large.
    tr_len = (tr_x != 0).sum(1)
    tr_len_np = tr_len.cpu().numpy()
    np_rng = np.random.default_rng(seed)
    if pack:
        P = pack_len
        assert P >= int(tr_len.max())
        R = int(math.ceil(batch_size * tr_len_np.mean() / P * (1 + pack_slack)))
        R = (R + 7) // 8 * 8
    else:
        P, R = T, batch_size
    print(f"layout: {R} rows x {P} slots for {batch_size} words/step", flush=True)

    @numba.njit(cache=True)
    def bfd_pack(lens, R, P):
        """Best-fit decreasing. Returns row, offset per word (row=-1 if it didn't fit)."""
        n = len(lens)
        order = np.argsort(-lens)
        row = np.full(n, -1, np.int64)
        off = np.zeros(n, np.int64)
        head = np.full(P + 1, -1, np.int64)  # rows by remaining capacity (linked list)
        nxt = np.full(R, -1, np.int64)
        used = 0
        for k in range(n):
            i = order[k]
            l = lens[i]
            c = l
            while c <= P and head[c] == -1:
                c += 1
            if c <= P:
                r = head[c]
                head[c] = nxt[r]
            elif used < R:
                r = used
                used += 1
                c = P
            else:
                continue
            row[i] = r
            off[i] = P - c
            nxt[r] = head[c - l]
            head[c - l] = r
        return row, off

    def sample_layout(idx=None):
        if idx is None:
            idx = np_rng.integers(len(train_words), size=batch_size)
        if pack:
            row, off = bfd_pack(tr_len_np[idx].astype(np.int64), R, P)
        else:
            row, off = np.arange(batch_size), np.zeros(batch_size, np.int64)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(
            dev, non_blocking=True
        )
        return to(idx), to(row), to(off)

    def word_states(x_all, pres_all, idx, gen=None):
        """Simulated game state per word: noisy frequency-ordered guesser, random turn."""
        B = len(idx)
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
        return w, pres, guessed

    def state_tensors(w, pres, guessed):
        lt = (w - 2).clamp(min=0)
        revealed = guessed.gather(1, lt) & (w >= 2)
        x = torch.where(w == 0, 0, torch.where(revealed, w, 1))
        wrong = (guessed & ~pres).float()
        set_target = (pres & ~guessed).float()
        return x, wrong, guessed, w, set_target

    def layout(x, w, row, off, R_, P_):
        """Scatter per-word (M,T) tensors into an (R_,P_) grid. Returns grid tensors."""
        M = len(x)
        j = torch.arange(T, device=dev)[None]
        lens = (x != 0).sum(1, keepdim=True)
        valid = (j < lens) & (row >= 0)[:, None]
        flat = (row[:, None] * P_ + off[:, None] + j)[valid]
        X = torch.zeros(R_ * P_, dtype=torch.long, device=dev)
        Wt = torch.zeros_like(X)
        POS = torch.zeros_like(X)
        SEG = torch.full_like(X, -1)
        X[flat] = x[valid]
        Wt[flat] = w[valid]
        POS[flat] = j.expand(M, T)[valid]
        SEG[flat] = torch.arange(M, device=dev)[:, None].expand(M, T)[valid]
        return [t.view(R_, P_) for t in (X, POS, SEG, Wt)]

    def make_inputs(w, pres, guessed, row=None, off=None, R_=None, P_=None):
        """Model inputs + targets. Default layout: one word per row (eval / val loss)."""
        x, wrong, guessed, w, set_target = state_tensors(w, pres, guessed)
        if row is None:
            row = torch.arange(len(x), device=dev)
            off = torch.zeros_like(row)
            R_, P_ = len(x), int((x != 0).sum(1).max())
        X, POS, SEG, Wt = layout(x, w, row, off, R_, P_)
        keep = row >= 0  # words that fit in the grid
        return X, POS, SEG, wrong, Wt, guessed, set_target, keep

    # ---------------- model ----------------
    class Attn(nn.Module):
        def __init__(s):
            super().__init__()
            s.c_attn = nn.Linear(n_embd, 3 * n_embd)
            s.c_proj = nn.Linear(n_embd, n_embd)
            s.drop = nn.Dropout(dropout)

        def forward(s, x, attn_mask):
            b, t, c = x.shape
            q, k, v = s.c_attn(x).split(c, 2)
            q, k, v = [
                z.view(b, t, n_head, c // n_head).transpose(1, 2) for z in (q, k, v)
            ]
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout if s.training else 0.0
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

        def forward(s, x, attn_mask):
            x = x + s.attn(s.ln_1(x), attn_mask)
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

        def forward(s, X, POS, SEG, wrong):
            """X, POS, SEG: (R,P) grid; SEG = word id per slot (-1 = padding).
            wrong: (M,NL) per word. Returns slot logits (R,P,29), set logits (M,NL)."""
            M = wrong.shape[0]
            valid = SEG >= 0
            seg = SEG.clamp(min=0)
            h = s.wte(X) + s.wpe(POS) + s.wrong_proj(wrong)[seg] * valid[..., None]
            h = s.drop(h)
            # attend only within the same word; padding slots attend to themselves
            # (avoids fully-masked rows, which would produce NaN)
            eye = torch.eye(X.shape[1], dtype=torch.bool, device=X.device)
            attn_mask = (SEG[:, :, None] == SEG[:, None, :]) & valid[:, None, :]
            attn_mask = (attn_mask | eye)[:, None]
            for blk in s.h:
                h = blk(h, attn_mask)
            h = s.ln_f(h)
            logits = s.lm_head(h)
            # per-word mean pooling; padding goes to a dummy row M
            idx = torch.where(valid, SEG, M).view(-1)
            hv = h.reshape(-1, h.shape[-1]).float()
            pooled = torch.zeros(M + 1, h.shape[-1], device=h.device).index_add_(
                0, idx, hv
            )
            cnt = torch.zeros(M + 1, device=h.device).index_add_(
                0, idx, torch.ones_like(idx, dtype=torch.float)
            )
            pooled = (pooled / cnt.clamp(min=1)[:, None])[:M].to(h.dtype)
            return logits, s.set_head(pooled)

    model = HangmanNet().to(dev)
    if init_from:
        runs.reload()
        model.load_state_dict(torch.load(init_from, map_location=dev))
        print("initialized from", init_from, flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    n_params_noemb = n_params - model.wpe.weight.numel()

    # PaLM-style FLOPs per computed position at padded length L: 6N + 12*n_layer*E*L.
    # MFU counts every computed position, padding included (the GPU does that work);
    # perf/letter_tokens_per_s counts only real letters.
    def flops_per_token(L):
        return 6 * n_params_noemb + 12 * n_layer * n_embd * L

    cmodel = torch.compile(model, dynamic=False)  # training grid shape is fixed
    # GRPO rollouts reuse cmodel on a few fixed grid sizes (ROLL_BUCKETS), one
    # compiled graph each, so allow more cached graphs than the default 8.
    torch._dynamo.config.cache_size_limit = 64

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

    def losses(m, X, POS, SEG, wrong, Wt, guessed, set_target, keep):
        logits, set_logits = m(X, POS, SEG, wrong)
        hidden = X == 1
        ce = F.cross_entropy(logits[hidden].float(), Wt[hidden])
        bce = F.binary_cross_entropy_with_logits(
            set_logits.float(), set_target, reduction="none"
        )
        wmask = (~guessed) & keep[:, None]
        bce = (bce * wmask).sum() / wmask.sum()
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
                    X, POS, SEG, wrong, *_ = make_inputs(w, pres, guessed)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, set_logits = model(X, POS, SEG, wrong)
                    p = logits.float().softmax(-1)[..., 2:]  # (n,L,NL) letter probs
                    hid = (X == 1).unsqueeze(-1).float()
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

    # ---------------- self-play (on-policy) game buffer ----------------
    # The current model plays training words with the "mean" rule, picking a random
    # unguessed letter with probability explore_eps per turn. For each game we keep the
    # turn at which each letter was guessed (rank; NL = never) and the number of decision
    # turns n, so state t is reconstructed as guessed = rank < t, as in word_states.
    @torch.no_grad()
    def rollout(n_games, chunk=8192):
        model.eval()
        idx_all = torch.randint(len(tr_x), (n_games,), device=dev)
        ranks, ns, wins = [], [], 0
        for i in range(0, n_games, chunk):
            idx = idx_all[i : i + chunk]
            w, pres = tr_x[idx], tr_pres[idx]
            n = len(idx)
            guessed = torch.zeros_like(pres)
            rank = torch.full((n, NL), NL, dtype=torch.long, device=dev)
            nt = torch.zeros(n, dtype=torch.long, device=dev)
            misses = torch.zeros(n, dtype=torch.long, device=dev)
            done = torch.zeros(n, dtype=torch.bool, device=dev)
            won = torch.zeros(n, dtype=torch.bool, device=dev)
            for turn in range(NL):
                if done.all():
                    break
                X, POS, SEG, wrong, *_ = make_inputs(w, pres, guessed)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(X, POS, SEG, wrong)
                p = logits.float().softmax(-1)[..., 2:]
                hid = (X == 1).unsqueeze(-1).float()
                score = (p * hid).sum(1) / hid.sum(1).clamp(min=1)
                explore = torch.rand(n, device=dev) < explore_eps
                score = torch.where(explore[:, None], torch.rand_like(score), score)
                g = score.masked_fill(guessed, -float("inf")).argmax(1)
                act = ~done
                rank[act, g[act]] = turn
                nt += act.long()
                guessed[act, g[act]] = True
                misses += (act & ~pres.gather(1, g[:, None]).squeeze(1)).long()
                solved = (pres & ~guessed).sum(1) == 0
                won |= act & solved & (misses < 6)
                done |= solved | (misses >= 6)
            ranks.append(rank)
            ns.append(nt)
            wins += won.sum().item()
        model.train()
        n_all = torch.cat(ns)
        return dict(
            idx_np=idx_all.cpu().numpy(),
            rank=torch.cat(ranks),
            n_np=n_all.cpu().numpy(),
            win=wins / n_games,
            turns=n_all.float().mean().item(),
        )

    buf = None

    # ---------------- GRPO ----------------
    # Policy: pi(letter | state) is proportional to mean_score(letter)^(1/temp) over
    # unguessed letters, where mean_score is the per-slot letter probability averaged
    # over hidden slots (the "mean" rule; greedy pi = the current best player).
    def policy_logp(logits, X, SEG, guessed, M, temp):
        p = logits.float().softmax(-1)[..., 2:]  # (R,P,NL)
        hid = (X == 1) & (SEG >= 0)
        idx = torch.where(hid, SEG, M).view(-1)
        ssum = torch.zeros(M + 1, NL, device=dev).index_add_(0, idx, p.reshape(-1, NL))
        cnt = torch.zeros(M + 1, device=dev).index_add_(
            0, idx, torch.ones_like(idx, dtype=torch.float)
        )
        mean = ssum[:M] / cnt[:M].clamp(min=1)[:, None]
        z = torch.log(mean.clamp(min=1e-8)) / temp
        return z.masked_fill(guessed, -float("inf")).log_softmax(-1)

    # Rollout packing: the games still in play each turn are packed best-fit-decreasing
    # into P-slot rows, like training batches. The row count is rounded up to a power
    # of two, so the compiled model sees only a handful of shapes.
    ROLL_BUCKETS = [2**k for k in range(4, 15)]  # 16 .. 16384 rows

    def roll_layout(lens_np):
        need = lens_np.sum() / P
        for Rb in ROLL_BUCKETS:
            if Rb < need:
                continue
            row, off = bfd_pack(lens_np, Rb, P)
            if (row >= 0).all():
                return Rb, row, off
        raise RuntimeError(f"{len(lens_np)} words do not fit {ROLL_BUCKETS[-1]} rows")

    @torch.no_grad()
    def play_sample(idx, temp, xs=None, ps=None, gen=None):
        """Play games on word indices idx (into xs/ps, default the training words),
        sampling letters from pi."""
        xs = tr_x if xs is None else xs
        ps = tr_pres if ps is None else ps
        w, pres = xs[idx], ps[idx]
        n = len(idx)
        guessed = torch.zeros_like(pres)
        rank = torch.full((n, NL), NL, dtype=torch.long, device=dev)
        nt = torch.zeros(n, dtype=torch.long, device=dev)
        misses = torch.zeros(n, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        won = torch.zeros(n, dtype=torch.bool, device=dev)
        pack_roll = pack and grpo_pack_rollout
        if pack_roll:
            L_np = (w != 0).sum(1).cpu().numpy().astype(np.int64)
        for turn in range(NL):
            # run the model only on games still in play (most end well before NL)
            a = torch.nonzero(~done).squeeze(1)
            if len(a) == 0:
                break
            wa, pa, ga = w[a], pres[a], guessed[a]
            if pack_roll:
                Rb, row, off = roll_layout(L_np[a.cpu().numpy()])
                row = torch.from_numpy(row).to(dev, non_blocking=True)
                off = torch.from_numpy(off).to(dev, non_blocking=True)
                X, POS, SEG, wrong, *_ = make_inputs(wa, pa, ga, row, off, Rb, P)
                net = cmodel
            else:
                X, POS, SEG, wrong, *_ = make_inputs(wa, pa, ga)
                net = model
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = net(X, POS, SEG, wrong)
            logp = policy_logp(logits, X, SEG, ga, len(a), temp)
            g = torch.multinomial(logp.exp(), 1, generator=gen).squeeze(1)
            rank[a, g] = turn
            nt[a] += 1
            ga[torch.arange(len(a), device=dev), g] = True
            guessed[a] = ga
            misses[a] += (~pa.gather(1, g[:, None]).squeeze(1)).long()
            solved = (pa & ~ga).sum(1) == 0
            won[a] = solved & (misses[a] < 6)
            done[a] = solved | (misses[a] >= 6)
        return rank, nt, won

    @torch.no_grad()
    def sampled_winrate(ws, temp, reps, chunk=8192, seed=0):
        """Win rate of the sampled policy: reps sampled games per word, averaged."""
        model.eval()
        xs, ps = encode(ws)
        idx_all = torch.arange(len(ws), device=dev).repeat(reps)
        gen = torch.Generator(device=dev).manual_seed(seed)
        wins = 0
        for i in range(0, len(idx_all), chunk):
            _, _, won = play_sample(idx_all[i : i + chunk], temp, xs, ps, gen)
            wins += won.sum().item()
        return wins / len(idx_all)

    def full_eval(prefix):
        out = {}
        for split, ws, reps in (("oos", oos_words, 8), ("test", test_words, 4)):
            for k, v in winrate(ws).items():
                out[f"{prefix}{split}/win_{k}"] = v
            out[f"{prefix}{split}/win_sample"] = sampled_winrate(ws, grpo_temp, reps)
        model.eval()
        return out

    class Ensemble(nn.Module):
        """Averages members' letter probabilities (returned as log-probs, so the
        softmax in winrate recovers the average) and their set-head logits."""

        def __init__(s, members):
            super().__init__()
            s.members = nn.ModuleList(members)

        def forward(s, X, POS, SEG, wrong):
            outs = [m(X, POS, SEG, wrong) for m in s.members]
            p = torch.stack([o[0].float().softmax(-1) for o in outs]).mean(0)
            sl = torch.stack([o[1].float() for o in outs]).mean(0)
            return p.clamp(min=1e-12).log(), sl

    def ensemble_eval():
        nonlocal model
        runs.reload()
        cache, out = {}, {}
        for gi, group in enumerate(ensemble.split(";")):
            paths = [q.strip() for q in group.split(",") if q.strip()]
            for q in paths:
                if q not in cache:
                    m = HangmanNet().to(dev).eval()
                    m.load_state_dict(torch.load(q, map_location=dev))
                    cache[q] = m
            model = Ensemble([cache[q] for q in paths]).eval()
            tag = "+".join(q.split("/")[2] for q in paths)
            res = {
                **{f"oos/win_{k}": v for k, v in winrate(oos_words).items()},
                **{f"test/win_{k}": v for k, v in winrate(test_words).items()},
            }
            print(f"ENSEMBLE {tag} | {res}", flush=True)
            for k, v in res.items():
                run.summary[f"g{gi}/{k}"] = v
            run.summary[f"g{gi}/members"] = tag
            out[tag] = res
        url = run.url
        run.finish()
        return {"url": url, **out}

    def grpo_loop():
        best, best_step, best_mode = -1.0, -1, ""
        ref = HangmanNet().to(dev)
        ref.load_state_dict(model.state_dict())
        ref.eval().requires_grad_(False)
        model.eval()  # no dropout: the sampling and the updated policy must match
        t_last, t_roll = time.time(), 0.0
        for step in range(steps + 1):
            if step % eval_every == 0 or step == steps:
                wr = winrate(val_words)
                wr["sample"] = sampled_winrate(val_words, grpo_temp, grpo_eval_reps)
                model.eval()
                log = {f"val/win_{k}": v for k, v in wr.items()}
                # select on whichever way of playing wins more: greedy (the mean
                # rule is the policy's argmax) or sampling from the policy
                mode = max(("mean", "sample"), key=lambda m: wr[m])
                if wr[mode] > best:
                    best, best_step, best_mode = wr[mode], step, mode
                    torch.save(model.state_dict(), f"/runs/{name}/best.pt")
                log["val/best_win"] = best
                wandb.log(log, step=step)
                print(f"step {step} | {log}", flush=True)
                t_last, t_roll = time.time(), 0.0
                if step == steps:
                    break

            # 1) rollouts: grpo_group sampled games for each of grpo_words words
            words_np = np_rng.integers(len(train_words), size=grpo_words)
            games_np = np.repeat(words_np, grpo_group)
            t0 = time.time()
            rank, nt, won = play_sample(torch.from_numpy(games_np).to(dev), grpo_temp)
            torch.cuda.synchronize()
            t_roll += time.time() - t0
            t0 = time.time()
            r = won.float().view(grpo_words, grpo_group)
            std = r.std(1, keepdim=True)
            adv = torch.where(
                std > 1e-6, (r - r.mean(1, keepdim=True)) / (std + 1e-6), 0.0
            )
            adv = adv.view(-1)
            nz = adv != 0
            n_nz = int(nz.sum())
            stats = {
                "grpo/sample_win": won.float().mean().item(),
                "grpo/frac_games_with_signal": n_nz / len(adv),
                "grpo/turns": nt.float().mean().item(),
            }
            if grpo_const_lr:  # warmup, then hold max_lr (no cosine decay)
                lr = max_lr * min(1.0, (step + 1) / warmup)
            else:
                lr = lr_at(step)
            for gp in opt.param_groups:
                gp["lr"] = lr
            if n_nz == 0:
                wandb.log(stats, step=step + 1)
                continue

            # 2) sample decision states uniformly from games with signal
            gid = torch.nonzero(nz).squeeze(1)
            pick = torch.multinomial(nt[gid].float(), batch_size, replacement=True)
            g = gid[pick]
            t = (torch.rand(batch_size, device=dev) * nt[g]).long()
            g_np = g.cpu().numpy()
            idx, row, off = sample_layout(games_np[g_np])
            w, pres = tr_x[idx], tr_pres[idx]
            guessed = rank[g] < t[:, None]
            action = (rank[g] == t[:, None]).float().argmax(1)
            X, POS, SEG, wrong, Wt, guessed, set_target, keep = make_inputs(
                w, pres, guessed, row, off, R, P
            )

            # 3) policy gradient with group-normalized advantages + exact KL to the start
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = cmodel(X, POS, SEG, wrong)
                with torch.no_grad():
                    ref_logits, _ = ref(X, POS, SEG, wrong)
            logp = policy_logp(logits, X, SEG, guessed, batch_size, grpo_temp)
            ref_logp = policy_logp(ref_logits, X, SEG, guessed, batch_size, grpo_temp)
            lp_a = logp.gather(1, action[:, None]).squeeze(1)
            k = keep.float()
            pg = -(adv[g] * lp_a * k).sum() / k.sum()
            # Guessed letters have logp = -inf. Zero them before subtracting: masking
            # after the fact (torch.where) still backpropagates NaN from -inf - -inf.
            pexp = logp.exp()  # exactly 0 for guessed letters
            lq = logp.masked_fill(guessed, 0.0)
            lr_ = ref_logp.masked_fill(guessed, 0.0)
            kl = ((pexp * (lq - lr_)).sum(1) * k).sum() / k.sum()
            ent = -((pexp * lq).sum(1) * k).sum() / k.sum()
            loss = pg + grpo_beta * kl - grpo_ent * ent
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                print(f"step {step}: non-finite loss, update skipped", flush=True)
                continue
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if (step + 1) % 10 == 0:
                torch.cuda.synchronize()
                now = time.time()
                stats.update(
                    {
                        "grpo/pg_loss": pg.item(),
                        "grpo/kl": kl.item(),
                        "grpo/entropy": ent.item(),
                        "grpo/dropped_states_frac": 1 - k.mean().item(),
                        "train/lr": lr,
                        "train/grad_norm": norm.item(),
                        "perf/s_per_step": (now - t_last) / 10,
                        "perf/rollout_frac": t_roll / (now - t_last),
                    }
                )
                t_last, t_roll = now, 0.0
            wandb.log(stats, step=step + 1)

        torch.save(model.state_dict(), f"/runs/{name}/final.pt")
        final = {"best_step": best_step, "best_mode": best_mode}
        final.update(full_eval("last/"))
        model.load_state_dict(torch.load(f"/runs/{name}/best.pt"))
        final.update(full_eval(""))
        final["n_test"] = len(test_words)
        for kk, v in final.items():
            run.summary[kk] = v
        print("FINAL", final, flush=True)
        runs.commit()
        url = run.url
        run.finish()
        return {"url": url, **final}

    # fixed validation batch of simulated states
    va_x, va_pres = encode(val_words)
    vgen = torch.Generator(device=dev).manual_seed(1234)
    vidx = torch.randint(len(va_x), (8192,), device=dev, generator=vgen)
    val_batch = make_inputs(*word_states(va_x, va_pres, vidx, gen=vgen))

    run = wandb.init(
        project="transformer-hangman-solver", name=name, config=cfg, job_type="train"
    )
    run.summary["n_params"] = n_params
    run.summary["flops_per_token"] = flops_per_token(P)
    run.summary["grid"] = f"{R}x{P}"
    print("W&B:", run.url, "| params:", f"{n_params:,}", flush=True)

    os.makedirs(f"/runs/{name}", exist_ok=True)
    if ensemble:
        return ensemble_eval()
    if grpo:
        return grpo_loop()
    best, best_step = -1.0, -1
    t_last, step_last = None, 0
    # per-log-window accumulators (GPU counters avoid a sync every step)
    win_tokens, win_flops = 0, 0.0
    win_letters = torch.zeros((), dtype=torch.long, device=dev)
    win_hidden = torch.zeros((), dtype=torch.long, device=dev)
    win_dropped = torch.zeros((), dtype=torch.long, device=dev)
    torch.cuda.synchronize()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vce, vbce = losses(model, *val_batch)
            wr = winrate(val_words)
            score = wr["mean"]  # select on the rule we report and play with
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
            win_tokens, win_flops = 0, 0.0
            win_letters.zero_()
            win_hidden.zero_()
            win_dropped.zero_()
            if step == steps:
                break

        if onpolicy_frac > 0 and step % rollout_every == 0:
            t0 = time.time()
            buf = rollout(rollout_games)
            wandb.log(
                {
                    "selfplay/win": buf["win"],
                    "selfplay/turns": buf["turns"],
                    "selfplay/seconds": time.time() - t0,
                },
                step=step,
            )
            torch.cuda.synchronize()
            t_last, step_last = time.time(), step  # keep rollout out of perf metrics
            win_tokens, win_flops = 0, 0.0
            win_letters.zero_()
            win_hidden.zero_()
            win_dropped.zero_()

        lr = lr_at(step)
        for gp in opt.param_groups:
            gp["lr"] = lr
        k = int(round(onpolicy_frac * batch_size)) if buf is not None else 0
        if k:
            # one uniformly chosen turn per self-play game, then simulator words
            g = np_rng.integers(len(buf["idx_np"]), size=k)
            t = np.floor(np_rng.random(k) * buf["n_np"][g]).astype(np.int64)
            idx_np = np.concatenate(
                [
                    buf["idx_np"][g],
                    np_rng.integers(len(train_words), size=batch_size - k),
                ]
            )
        else:
            idx_np = None
        idx, row, off = sample_layout(idx_np)
        w, pres, guessed = word_states(tr_x, tr_pres, idx)
        if k:
            g_t = torch.from_numpy(g).to(dev)
            t_t = torch.from_numpy(t).to(dev)
            guessed[:k] = buf["rank"][g_t] < t_t[:, None]
        batch = make_inputs(w, pres, guessed, row, off, R, P)
        win_tokens += R * P
        win_flops += R * P * flops_per_token(P)
        win_letters += (batch[0] != 0).sum()
        win_hidden += (batch[0] == 1).sum()
        win_dropped += (~batch[-1]).sum()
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
            n_win = step + 1 - step_last
            span = now - t_last  # excludes eval time
            dt = span / n_win  # s/step
            letters, hidden = win_letters.item(), win_hidden.item()
            dropped = win_dropped.item()
            perf = {
                # computed positions incl. padding
                "perf/tokens_per_s": win_tokens / span,
                # real letters only (excludes '.' padding)
                "perf/letter_tokens_per_s": letters / span,
                # hidden '_' letters (targets of the per-position loss)
                "perf/hidden_tokens_per_s": hidden / span,
                "perf/pad_frac": 1 - letters / win_tokens,
                "perf/examples_per_s": (batch_size * n_win - dropped) / span,
                "perf/ms_per_step": dt * 1000,
                "perf/mfu": win_flops / span / H100_BF16_PEAK_FLOPS,
                "perf/dropped_words_frac": dropped / (batch_size * n_win),
            }
            t_last, step_last = now, step + 1
            win_tokens, win_flops = 0, 0.0
            win_letters.zero_()
            win_hidden.zero_()
            win_dropped.zero_()
            wandb.log(
                {
                    "train/loss": loss.item(),
                    "train/ce": ce.item(),
                    "train/bce": bce.item(),
                    "train/lr": lr,
                    "train/grad_norm": norm.item(),
                    **perf,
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
def main(
    name: str = "gamestate_v1",
    steps: int = 12000,
    eval_every: int = 1000,
    pack: bool = True,
    init_from: str = "",
    onpolicy_frac: float = 0.0,
    max_lr: float = 6e-4,
    warmup: int = 200,
    rollout_every: int = 500,
    grpo: bool = False,
    grpo_beta: float = 0.02,
    grpo_temp: float = 1.0,
    grpo_eval_reps: int = 4,
    grpo_ent: float = 0.0,
    grpo_const_lr: bool = False,
    grpo_pack_rollout: bool = False,
):
    r = train.remote(
        grpo=grpo,
        grpo_beta=grpo_beta,
        grpo_temp=grpo_temp,
        grpo_eval_reps=grpo_eval_reps,
        grpo_ent=grpo_ent,
        grpo_const_lr=grpo_const_lr,
        grpo_pack_rollout=grpo_pack_rollout,
        name=name,
        steps=steps,
        eval_every=eval_every,
        pack=pack,
        init_from=init_from,
        onpolicy_frac=onpolicy_frac,
        max_lr=max_lr,
        warmup=warmup,
        rollout_every=rollout_every,
    )
    print("RESULT", r)
