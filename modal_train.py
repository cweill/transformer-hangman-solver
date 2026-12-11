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

--backbone nanochat swaps in Karpathy's nanochat transformer, made bidirectional:
rotary positions (restarting per word), QK-norm, ReLU^2, no biases, parameter-free
RMSNorm, untied softcapped lm_head, resid/x0 lambdas, value embeddings, backout, and
the Muon/AdamW optimizer with nanochat's batch-scaled LRs and warmup/flat/warmdown
schedule. GRPO fine-tuning uses plain AdamW (--max-lr) for either backbone.
Checkpoints are loaded with whichever backbone their keys belong to.

Run:  uvx modal run --detach modal_train.py [--steps N --name NAME]
W&B logging reads a Modal secret holding WANDB_API_KEY, named by WANDB_SECRET
(default "wandb"), from the environment or a .env file next to this one.
"""

import os

import modal

REPO = os.path.dirname(os.path.abspath(__file__)) + "/"
if modal.is_local():  # the secret is chosen when the app is defined locally
    from dotenv import load_dotenv

    load_dotenv(REPO + ".env")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.7.1", "wandb", "numpy<2", "numba")
    .add_local_file(REPO + "training_dictionary.txt", "/data/training_dictionary.txt")
    .add_local_file(REPO + "test_dictionary.txt", "/data/test_dictionary.txt")
    .add_local_dir(REPO + "data_trexquant", "/data/trexquant")
)
# MODAL_APP_NAME lets benchmarks run under another app name than the deployed one
app = modal.App(os.environ.get("MODAL_APP_NAME", "hangman-train"), image=image)
runs = modal.Volume.from_name("hangman-runs", create_if_missing=True)

H100_BF16_PEAK_FLOPS = 989.5e12  # dense


@app.function(
    gpu="H100",
    timeout=4 * 3600,
    secrets=[modal.Secret.from_name(os.environ.get("WANDB_SECRET", "wandb"))],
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
    grpo_cudagraph: bool = False,  # replay CUDA graphs of the rollout forward pass
    # (games padded to a few fixed batch/width buckets, one graph each)
    grpo_cudagraph_compile: bool = False,  # as --grpo-cudagraph, but graphs of a
    # torch.compile'd forward (one dynamic-shape compile, fuses the bandwidth-bound
    # elementwise ops that dominate the rollout)
    grpo_bench: int = 0,  # benchmark only: eager vs CUDA-graph rollouts, then this
    # many GRPO steps each way (no evals, no W&B); see grpo_benchmark()
    dataset: str = "nltk",  # nltk (original split) or trexquant (see data_trexquant/)
    ensemble: str = "",  # eval only: ';'-separated groups of ','-separated checkpoints
    eval_rules: str = "mean,pos,set",  # letter-choice rules scored by --ensemble
    ensemble_combs: str = "prob",  # how --ensemble combines members: prob, logprob,
    # calprob, callogprob ("cal": each member temperature-fitted on validation first)
    backbone: str = "gpt",  # "gpt" (the original) or "nanochat"
    # nanochat-only (supervised training); defaults are nanochat's, LRs before scaling
    lr_scale: float = -1.0,  # batch LR factor; -1 = nanochat rule sqrt(tokens/2^19)
    matrix_lr: float = 0.02,  # Muon
    embedding_lr: float = 0.3,
    unembedding_lr: float = 0.008,
    scalar_lr: float = 0.5,
    muon_wd_ref: float = 0.28,  # reference Muon WD, scaled by batch and horizon
    wd_horizon: int = 0,  # steps assumed by the Muon WD horizon rule (0 = steps)
    warmdown_ratio: float = 0.65,
    final_lr_frac: float = 0.05,
    value_embeds: bool = True,
    rope_base: float = 10000.0,
):
    cfg = dict(locals())  # hyperparameters only; must precede imports
    assert backbone in ("gpt", "nanochat"), backbone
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
    # max word length: 25 as in the notebook; 29 for Trexquant, whose longest words
    # (e.g. "trinitrophenylmethylnitramine") have 29 letters
    T = 29 if dataset == "trexquant" else 25

    # ---------------- data ----------------
    vocab = [".", "_", "-"] + list("abcdefghijklmnopqrstuvwxyz")  # 29 tokens
    stoi = {c: i for i, c in enumerate(vocab)}
    NL = 27  # guessable chars: '-', a..z  -> letter index = char_id - 2
    legacy_words = []
    if dataset == "trexquant":
        # train/val: the Trexquant challenge list; test/oos: NLTK English words not
        # in it (see data_trexquant/README.md)
        rd = lambda n: open(f"/data/trexquant/{n}.txt").read().split()
        # training words: the official Trexquant list, unchanged
        train_words, val_words = rd("words_250000_train"), rd("val")
        oos_words, test_words = rd("oos"), rd("test")
        legacy_words = rd("legacy_test")  # original test words not in Trexquant
    else:  # NLTK split, same as the notebook
        words = open("/data/training_dictionary.txt").read().splitlines()
        random.seed(42)
        random.shuffle(words)
        train_words = words[:-6000]
        oos_words = words[-6000:-3000]  # notebook's "out of sample" split
        val_words = words[-3000:]  # checkpoint selection
        test_words = [
            w
            for w in open("/data/test_dictionary.txt").read().splitlines()
            if 0 < len(w) <= T and set(w) <= set(vocab[2:])
        ]
    # extra test splits scored at the end of a run (only for --dataset trexquant)
    extra_splits = [("legacy", legacy_words)] if legacy_words else []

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

    # ---------------- model (nanochat backbone, bidirectional) ----------------
    head_dim = n_embd // n_head

    def rmsnorm(x):  # parameter-free RMSNorm
        return F.rms_norm(x, (x.size(-1),))

    def has_ve(i):  # alternating layers, last layer always included
        return value_embeds and i % 2 == (n_layer - 1) % 2

    def apply_rotary_emb(x, cos, sin):  # x: (B,T,H,D); cos/sin: (B,T,1,D/2)
        d = x.shape[3] // 2
        x1, x2 = x[..., :d], x[..., d:]
        return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)

    class NCAttn(nn.Module):
        def __init__(s, i):
            super().__init__()
            s.c_q = nn.Linear(n_embd, n_embd, bias=False)
            s.c_k = nn.Linear(n_embd, n_embd, bias=False)
            s.c_v = nn.Linear(n_embd, n_embd, bias=False)
            s.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            s.ve_gate = nn.Linear(12, n_head, bias=False) if has_ve(i) else None
            s.drop = nn.Dropout(dropout)

        def forward(s, x, ve, cos_sin, attn_mask):
            B, T, C = x.shape
            q = s.c_q(x).view(B, T, n_head, head_dim)
            k = s.c_k(x).view(B, T, n_head, head_dim)
            v = s.c_v(x).view(B, T, n_head, head_dim)
            if ve is not None:  # value residual (ResFormer), gated per head
                gate = 3 * torch.sigmoid(s.ve_gate(x[..., :12]))
                v = v + gate.unsqueeze(-1) * ve.view(B, T, n_head, head_dim)
            cos, sin = cos_sin
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
            q, k = rmsnorm(q) * 1.2, rmsnorm(k) * 1.2  # QK norm
            q, k, v = (z.transpose(1, 2) for z in (q, k, v))
            # bidirectional within a word: the segment mask replaces is_causal
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout if s.training else 0.0
            )
            return s.drop(s.c_proj(y.transpose(1, 2).reshape(B, T, C)))

    class NCMLP(nn.Module):
        def __init__(s):
            super().__init__()
            s.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
            s.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)
            s.drop = nn.Dropout(dropout)

        def forward(s, x):
            return s.drop(s.c_proj(F.relu(s.c_fc(x)).square()))

    class NCBlock(nn.Module):
        def __init__(s, i):
            super().__init__()
            s.attn = NCAttn(i)
            s.mlp = NCMLP()

        def forward(s, x, ve, cos_sin, attn_mask):
            x = x + s.attn(rmsnorm(x), ve, cos_sin, attn_mask)
            return x + s.mlp(rmsnorm(x))

    class NCHangmanNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.wte = nn.Embedding(29, n_embd)
            s.wrong_proj = nn.Linear(NL, n_embd, bias=False)
            s.drop = nn.Dropout(dropout)
            s.h = nn.ModuleList([NCBlock(i) for i in range(n_layer)])
            s.lm_head = nn.Linear(n_embd, 29, bias=False)
            s.set_head = nn.Linear(n_embd, NL)
            s.resid_lambdas = nn.Parameter(torch.ones(n_layer))
            s.x0_lambdas = nn.Parameter(torch.zeros(n_layer))
            s.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
            s.value_embeds = nn.ModuleDict(
                {str(i): nn.Embedding(29, n_embd) for i in range(n_layer) if has_ve(i)}
            )
            ch = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
            freqs = torch.outer(torch.arange(T, dtype=torch.float32), rope_base**-ch)
            s.register_buffer("cos", freqs.cos(), persistent=False)  # (T, D/2)
            s.register_buffer("sin", freqs.sin(), persistent=False)
            s.init_weights()

        @torch.no_grad()
        def init_weights(s):  # nanochat's init
            nn.init.normal_(s.wte.weight, 0.0, 0.8)
            nn.init.normal_(s.wrong_proj.weight, 0.0, 0.8 / NL**0.5)
            nn.init.normal_(s.lm_head.weight, 0.0, 0.001)
            nn.init.normal_(s.set_head.weight, 0.0, 0.001)
            nn.init.zeros_(s.set_head.bias)
            b = 3**0.5 * n_embd**-0.5
            for blk in s.h:
                for m in (blk.attn.c_q, blk.attn.c_k, blk.attn.c_v):
                    nn.init.uniform_(m.weight, -b, b)
                nn.init.zeros_(blk.attn.c_proj.weight)
                nn.init.uniform_(blk.mlp.c_fc.weight, -b * 0.4, b * 0.4)
                nn.init.zeros_(blk.mlp.c_proj.weight)
                if blk.attn.ve_gate is not None:
                    nn.init.uniform_(blk.attn.ve_gate.weight, 0.0, 0.02)
            for i in range(n_layer):
                s.resid_lambdas[i] = 1.15 - 0.10 * i / max(n_layer - 1, 1)
                s.x0_lambdas[i] = 0.20 - 0.15 * i / max(n_layer - 1, 1)
            s.backout_lambda.fill_(0.2)
            for ve in s.value_embeds.values():
                nn.init.uniform_(ve.weight, -b, b)

        def forward(s, X, POS, SEG, wrong):
            """X, POS, SEG: (R,P) grid; SEG = word id per slot (-1 = padding).
            wrong: (M,NL) per word. Returns slot logits (R,P,29), set logits (M,NL)."""
            M = wrong.shape[0]
            valid = SEG >= 0
            seg = SEG.clamp(min=0)
            h = s.wte(X) + s.wrong_proj(wrong)[seg] * valid[..., None]
            h = s.drop(rmsnorm(h))
            # rotary positions restart at 0 for each word (POS), so packing is exact
            cos_sin = (s.cos[POS][:, :, None, :], s.sin[POS][:, :, None, :])
            # attend only within the same word; padding slots attend to themselves
            eye = torch.eye(X.shape[1], dtype=torch.bool, device=X.device)
            attn_mask = (SEG[:, :, None] == SEG[:, None, :]) & valid[:, None, :]
            attn_mask = (attn_mask | eye)[:, None]
            x0, x_back = h, None
            for i, blk in enumerate(s.h):
                h = s.resid_lambdas[i] * h + s.x0_lambdas[i] * x0
                ve = s.value_embeds[str(i)](X) if str(i) in s.value_embeds else None
                h = blk(h, ve, cos_sin, attn_mask)
                if i == n_layer // 2:
                    x_back = h
            h = rmsnorm(h - s.backout_lambda * x_back)
            logits = s.lm_head(h).float()
            logits = 15 * torch.tanh(logits / 15)  # softcap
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

    # ---------------- MuonAdamW (single GPU port of nanochat/optim.py) ----------------
    polar_express_coeffs = [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ]

    @torch.compile(dynamic=False, fullgraph=True)
    def adamw_step_fused(
        p, grad, exp_avg, exp_avg_sq, step_t, lr_t, b1_t, b2_t, eps_t, wd_t
    ):
        p.mul_(1 - lr_t * wd_t)
        exp_avg.lerp_(grad, 1 - b1_t)
        exp_avg_sq.lerp_(grad.square(), 1 - b2_t)
        bias1 = 1 - b1_t**step_t
        bias2 = 1 - b2_t**step_t
        denom = (exp_avg_sq / bias2).sqrt() + eps_t
        p.add_(exp_avg / denom * (-lr_t / bias1))

    @torch.compile(dynamic=False, fullgraph=True)
    def muon_step_fused(
        g, params, mbuf, vbuf, mom_t, lr_t, wd_t, b2_t, ns_steps: int, red_dim: int
    ):
        mbuf.lerp_(g, 1 - mom_t)  # Nesterov momentum
        g = g.lerp_(mbuf, mom_t)
        X = g.bfloat16()
        target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
        row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        X = X * (target / row_norm).to(X.dtype)  # MuonEq row equilibration
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
        if g.size(-2) > g.size(-1):
            for a, b, c in polar_express_coeffs[:ns_steps]:
                A = X.mT @ X
                X = a * X + X @ (b * A + c * (A @ A))
        else:
            for a, b, c in polar_express_coeffs[:ns_steps]:
                A = X @ X.mT
                X = a * X + (b * A + c * (A @ A)) @ X
        g = X.to(params.dtype)
        tn = min(g.size(-2), g.size(-1)) ** 0.5  # Muon+ renormalization
        g = g * (tn / g.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6))
        v_mean = g.square().mean(
            dim=red_dim, keepdim=True
        )  # NorMuon variance reduction
        n_red = g.size(red_dim)
        v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * n_red).sqrt()
        vbuf.lerp_(v_mean, 1 - b2_t)
        step_size = vbuf.clamp_min(1e-10).rsqrt()
        v_norm_new = (
            ((v_mean * n_red) * step_size.square())
            .sum(dim=(-2, -1), keepdim=True)
            .sqrt()
        )
        g = g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10)))
        mask = (g * params) >= 0  # cautious weight decay
        params.sub_(lr_t * g + lr_t * wd_t * params * mask)

    class MuonAdamW(torch.optim.Optimizer):
        def __init__(s, param_groups):
            super().__init__(param_groups, defaults={})
            cpu = lambda: torch.tensor(0.0, dtype=torch.float32, device="cpu")
            s._t = {k: cpu() for k in "step lr b1 b2 eps wd mom".split()}

        @torch.no_grad()
        def step(s):
            t = s._t
            for g in s.param_groups:
                if g["kind"] == "adamw":
                    for p in g["params"]:
                        if p.grad is None:
                            continue
                        st = s.state[p]
                        if not st:
                            st["step"] = 0
                            st["m"] = torch.zeros_like(p)
                            st["v"] = torch.zeros_like(p)
                        st["step"] += 1
                        t["step"].fill_(st["step"])
                        t["lr"].fill_(g["lr"])
                        t["b1"].fill_(g["betas"][0])
                        t["b2"].fill_(g["betas"][1])
                        t["eps"].fill_(g["eps"])
                        t["wd"].fill_(g["weight_decay"])
                        adamw_step_fused(
                            p,
                            p.grad,
                            st["m"],
                            st["v"],
                            t["step"],
                            t["lr"],
                            t["b1"],
                            t["b2"],
                            t["eps"],
                            t["wd"],
                        )
                else:
                    ps = g["params"]
                    shape = ps[0].shape
                    st = s.state[ps[0]]
                    if not st:
                        st["m"] = torch.zeros(len(ps), *shape, device=ps[0].device)
                        vs = (
                            (len(ps), shape[-2], 1)
                            if shape[-2] >= shape[-1]
                            else (len(ps), 1, shape[-1])
                        )
                        st["v"] = torch.zeros(vs, device=ps[0].device)
                    red_dim = -1 if shape[-2] >= shape[-1] else -2
                    grads = torch.stack([p.grad for p in ps])
                    stacked = torch.stack(ps)
                    t["mom"].fill_(g["momentum"])
                    t["b2"].fill_(g["beta2"])
                    t["lr"].fill_(g["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5)
                    t["wd"].fill_(g["weight_decay"])
                    muon_step_fused(
                        grads,
                        stacked,
                        st["m"],
                        st["v"],
                        t["mom"],
                        t["lr"],
                        t["wd"],
                        t["b2"],
                        g["ns_steps"],
                        red_dim,
                    )
                    torch._foreach_copy_(ps, list(stacked.unbind(0)))

    def build_net(sd=None):
        """A model of the backbone sd's keys belong to (default: --backbone)."""
        nanochat = backbone == "nanochat" if sd is None else "wpe.weight" not in sd
        net = (NCHangmanNet if nanochat else HangmanNet)().to(dev)
        if sd is not None:
            net.load_state_dict(sd)
        return net

    if init_from:
        runs.reload()
        sd = torch.load(init_from, map_location=dev)
        ck = "gpt" if "wpe.weight" in sd else "nanochat"
        assert ck == backbone, f"{init_from} is a {ck} checkpoint; pass --backbone {ck}"
        model = build_net(sd)
        print("initialized from", init_from, flush=True)
    else:
        model = build_net()
    n_params = sum(p.numel() for p in model.parameters())
    if backbone == "gpt":
        n_params_noemb = n_params - model.wpe.weight.numel()
    else:  # matmul params per position: blocks + lm_head (as nanochat counts them)
        n_params_noemb = sum(p.numel() for p in model.h.parameters())
        n_params_noemb += model.lm_head.weight.numel()

    # PaLM-style FLOPs per computed position at padded length L: 6N + 12*n_layer*E*L.
    # MFU counts every computed position, padding included (the GPU does that work);
    # perf/letter_tokens_per_s counts only real letters.
    def flops_per_token(L):
        return 6 * n_params_noemb + 12 * n_layer * n_embd * L

    cmodel = torch.compile(model, dynamic=False)  # training grid shape is fixed
    # GRPO rollouts reuse cmodel on a few fixed grid sizes (ROLL_BUCKETS), one
    # compiled graph each, so allow more cached graphs than the default 8.
    torch._dynamo.config.cache_size_limit = 64

    if backbone == "gpt" or grpo:  # AdamW + warmup/cosine (absolute LR)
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

        def set_lr(it):
            lr = lr_at(it)
            for gp in opt.param_groups:
                gp["lr"] = lr
            return lr

        grad_clip = 1.0
    else:
        # nanochat's optimizer split and batch-size scaling (base_train.py / gpt.py)
        tok_per_step = batch_size * float(tr_len_np.mean())
        B_REF = 2**19
        bscale = lr_scale if lr_scale > 0 else (tok_per_step / B_REF) ** 0.5
        dscale = (n_embd / 768) ** -0.5  # AdamW LRs scale with 1/sqrt(d_model)
        # Muon WD: lambda_ref * sqrt(B/B_ref) * (D_ref/D); D_ref = 12 * d12 scaling params
        D_REF = 12 * (12 * 12 * 768**2 + 768 * 32768)
        # wd_horizon: steps used for D (default: steps); short probes pass 24000 so they
        # use the full run's WD instead of a huge one
        D = tok_per_step * (wd_horizon if wd_horizon > 0 else steps)
        muon_wd = muon_wd_ref * (tok_per_step / B_REF) ** 0.5 * D_REF / D
        print(f"lr batch scale {bscale:.4f}, muon wd {muon_wd:.4f}", flush=True)
        matrix_params = list(model.h.parameters())
        ve_gates = [
            p for p in matrix_params if p.shape[-1] == 12
        ]  # tiny gates -> AdamW
        matrix_params = [p for p in matrix_params if p.shape[-1] != 12]
        adam = lambda ps, lr, betas, wd: dict(
            kind="adamw", params=ps, lr=lr, betas=betas, eps=1e-10, weight_decay=wd
        )
        groups = [
            adam(
                [model.lm_head.weight, *model.set_head.parameters()],
                unembedding_lr * bscale * dscale,
                (0.8, 0.96),
                0.01,
            ),
            adam(
                [model.wte.weight, model.wrong_proj.weight],
                embedding_lr * bscale * dscale,
                (0.8, 0.995),
                0.001,
            ),
            adam([model.resid_lambdas], scalar_lr * 0.01 * bscale, (0.8, 0.95), 0.05),
            adam([model.x0_lambdas], scalar_lr * bscale, (0.96, 0.95), 0.0),
            adam([model.backout_lambda, *ve_gates], 0.2, (0.8, 0.95), 0.0),
        ]
        if value_embeds:
            groups.append(
                adam(
                    list(model.value_embeds.parameters()),
                    embedding_lr * bscale * dscale * 0.5,
                    (0.8, 0.995),
                    0.01,
                )
            )
        for shape in sorted({tuple(p.shape) for p in matrix_params}):
            groups.append(
                dict(
                    kind="muon",
                    params=[p for p in matrix_params if tuple(p.shape) == shape],
                    lr=matrix_lr * bscale,
                    momentum=0.95,
                    ns_steps=5,
                    beta2=0.9,
                    weight_decay=muon_wd,
                )
            )
        assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
        opt = MuonAdamW(groups)
        for gp in opt.param_groups:
            gp["initial_lr"] = gp["lr"]

        def lr_at(it):
            """LR multiplier: linear warmup, flat, linear warmdown to final_lr_frac."""
            wd_iters = round(warmdown_ratio * steps)
            if it < warmup:
                return (it + 1) / warmup
            if it <= steps - wd_iters:
                return 1.0
            prog = (steps - it) / wd_iters
            return prog + (1 - prog) * final_lr_frac

        def set_lr(it):
            """Applies nanochat's LR, Muon momentum and Muon WD schedules; returns LR mult."""
            mult = lr_at(it)
            wd_start = steps - round(warmdown_ratio * steps)
            if it < 400:
                mom = 0.85 + (0.97 - 0.85) * it / 400
            elif it >= wd_start:
                mom = 0.97 + (0.90 - 0.97) * (it - wd_start) / max(1, steps - wd_start)
            else:
                mom = 0.97
            for gp in opt.param_groups:
                gp["lr"] = gp["initial_lr"] * mult
                if gp["kind"] == "muon":
                    gp["momentum"] = mom
                    gp["weight_decay"] = (
                        muon_wd * 0.5 * (1 + math.cos(math.pi * it / steps))
                    )
            return mult

        grad_clip = float("inf")  # nanochat: no clipping (the norm is still logged)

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
                    mean = (p * hid).sum(1) / hid.sum(1).clamp(min=1)
                    if rule == "mean":
                        score = mean
                    elif rule == "pos":  # P(letter appears in >=1 hidden slot)
                        score = 1 - torch.exp(
                            (torch.log1p(-p.clamp(max=1 - 1e-6)) * hid).sum(1)
                        )
                    elif rule.startswith("safe"):
                        # play safe near a loss: the mean rule, except that once
                        # misses >= k, pick the letter most likely to be in the word
                        # (least likely to miss). "safeK" estimates that from the
                        # slots (P(appears in >=1 hidden slot)), "safesetK" from the
                        # set head.
                        if rule.startswith("safeset"):
                            k = int(rule[7:])
                            hitp = set_logits.float()
                        else:
                            k = int(rule[4:])
                            hitp = 1 - torch.exp(
                                (torch.log1p(-p.clamp(max=1 - 1e-6)) * hid).sum(1)
                            )
                        risky = (misses >= k)[:, None]
                        score = torch.where(risky, hitp, mean)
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

    # CUDA-graph rollouts: the rollout is a sequential loop of small forward passes
    # over a shrinking set of games, so it pays a kernel launch (and a few host syncs
    # in make_inputs) per op. Instead each turn's games are padded to a fixed
    # (games, width) bucket, one word per row as in the eager path, copied into that
    # bucket's static buffers, and a CUDA graph of state_tensors -> model ->
    # policy_logp is replayed. Graphs are captured lazily, one per bucket used, and
    # share one memory pool (they are replayed one at a time on one stream). The
    # weights are read in place, so optimizer updates are seen by later replays.
    GRAPH_B = [64, 128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 3584, 4096]
    GRAPH_B += [6144, 8192]  # sampled_winrate plays 8192 games at a time
    GRAPH_P = [12, 16, 20, 24, T]

    class GraphedPolicy:
        def __init__(s, compiled=False):
            s.graphs, s.pool, s.capture_s, s.cap_times = {}, None, 0.0, []
            s.side = torch.cuda.Stream()  # one warmup stream for every capture
            # compiled: torch.compile the captured function once with symbolic
            # shapes (fuses the elementwise ops), then graph it per bucket as before
            s.fn = torch.compile(s._logp, dynamic=True) if compiled else s._logp

        def _logp(s, w, pres, guessed, temp):
            Bb, Pb = w.shape
            x, wrong, guessed, _, _ = state_tensors(w, pres, guessed)
            valid = x != 0
            POS = torch.arange(Pb, device=dev)[None].expand(Bb, Pb) * valid
            SEG = torch.where(valid, torch.arange(Bb, device=dev)[:, None], -1)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                logits, _ = model(x, POS, SEG, wrong)
            return policy_logp(logits, x, SEG, guessed, Bb, temp)

        @torch.no_grad()  # also when called from precapture
        def _capture(s, Bb, Pb, temp):
            t0 = time.time()
            st = dict(
                w=torch.zeros(Bb, Pb, dtype=torch.long, device=dev),
                pres=torch.zeros(Bb, NL, dtype=torch.bool, device=dev),
                guessed=torch.zeros(Bb, NL, dtype=torch.bool, device=dev),
            )
            st["w"][:, 0] = 2  # a dummy one-letter word per row for the warmup
            side = s.side
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):  # warm up (cuBLAS/SDPA workspaces)
                for _ in range(2):
                    s.fn(st["w"], st["pres"], st["guessed"], temp)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=s.pool):
                st["out"] = s.fn(st["w"], st["pres"], st["guessed"], temp)
            if s.pool is None:
                s.pool = g.pool()
            st["graph"] = g
            torch.cuda.synchronize()
            s.capture_s += time.time() - t0
            s.cap_times.append((Bb, Pb, round(time.time() - t0, 3)))
            if grpo_bench:
                print(
                    f"captured {Bb}x{Pb} in {time.time() - t0:.2f}s, allocated "
                    f"{torch.cuda.memory_allocated() / 2**30:.2f} GB, reserved "
                    f"{torch.cuda.memory_reserved() / 2**30:.2f} GB",
                    flush=True,
                )
            return st

        def precapture(s, temp, n_max):
            """Capture every bucket a rollout of up to n_max games can use, largest
            first, so training never stalls on a capture."""
            top = next(b for b in GRAPH_B if b >= n_max)
            for Bb in reversed([b for b in GRAPH_B if b <= top]):
                for Pb in reversed(GRAPH_P):
                    if (Bb, Pb, temp) not in s.graphs:
                        s.graphs[(Bb, Pb, temp)] = s._capture(Bb, Pb, temp)

        def __call__(s, w, pres, guessed, a, n, maxlen, temp):
            """logp (n,NL) for games a (n of them, longest word maxlen); valid only
            until the next call (the graphs share their memory)."""
            Bb = next((b for b in GRAPH_B if b >= n), None)
            if Bb is None:
                return None  # too many games for any bucket: caller runs eagerly
            Pb = next(p for p in GRAPH_P if p >= maxlen)
            key = (Bb, Pb, temp)
            if key not in s.graphs:
                s.graphs[key] = s._capture(Bb, Pb, temp)
            st = s.graphs[key]
            torch.index_select(w[:, :Pb], 0, a, out=st["w"][:n])
            torch.index_select(pres, 0, a, out=st["pres"][:n])
            torch.index_select(guessed, 0, a, out=st["guessed"][:n])
            if n < Bb:  # padding rows: empty words (SEG = -1 everywhere)
                st["w"][n:].zero_()
                st["pres"][n:].zero_()
                st["guessed"][n:].zero_()
            st["graph"].replay()
            return st["out"][:n]

    graphed = None
    if grpo_cudagraph or grpo_cudagraph_compile:
        graphed = GraphedPolicy(compiled=grpo_cudagraph_compile)

    @torch.no_grad()
    def play_sample(
        idx, temp, xs=None, ps=None, gen=None, use_graph=None, u=None, record=False
    ):
        """Play games on word indices idx (into xs/ps, default the training words),
        sampling letters from pi. use_graph: replay CUDA graphs of the forward pass
        (default --grpo-cudagraph[-compile]; a GraphedPolicy picks which graphs). Benchmark/testing only: u (NL,n,NL) uniforms
        pick letters by Gumbel-max instead of torch.multinomial (u = None and
        temp = 0 is not supported; pass u to compare two implementations exactly);
        record also returns each turn's log-prob of the chosen letter (n,NL)."""
        xs = tr_x if xs is None else xs
        ps = tr_pres if ps is None else ps
        if use_graph is None:
            use_graph = graphed is not None
        pol = use_graph if isinstance(use_graph, GraphedPolicy) else graphed
        use_graph = bool(use_graph)
        w, pres = xs[idx], ps[idx]
        n = len(idx)
        guessed = torch.zeros_like(pres)
        rank = torch.full((n, NL), NL, dtype=torch.long, device=dev)
        nt = torch.zeros(n, dtype=torch.long, device=dev)
        misses = torch.zeros(n, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        won = torch.zeros(n, dtype=torch.bool, device=dev)
        lp_rec = torch.zeros(n, NL, device=dev) if record else None
        pack_roll = pack and grpo_pack_rollout and not use_graph
        if pack_roll or use_graph:
            L_np = (w != 0).sum(1).cpu().numpy().astype(np.int64)
        for turn in range(NL):
            # run the model only on games still in play (most end well before NL)
            a = torch.nonzero(~done).squeeze(1)
            if len(a) == 0:
                break
            wa, pa, ga = w[a], pres[a], guessed[a]
            logp = None
            if use_graph:
                logp = pol(
                    w, pres, guessed, a, len(a), L_np[a.cpu().numpy()].max(), temp
                )
            if logp is None:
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
            if u is None:
                g = torch.multinomial(logp.exp(), 1, generator=gen).squeeze(1)
            else:  # Gumbel-max with given uniforms: same letters for the same logp
                g = (logp - torch.log(-torch.log(u[turn][a]))).argmax(1)
            if record:
                lp_rec[a, turn] = logp.gather(1, g[:, None]).squeeze(1)
            rank[a, g] = turn
            nt[a] += 1
            ga[torch.arange(len(a), device=dev), g] = True
            guessed[a] = ga
            misses[a] += (~pa.gather(1, g[:, None]).squeeze(1)).long()
            solved = (pa & ~ga).sum(1) == 0
            won[a] = solved & (misses[a] < 6)
            done[a] = solved | (misses[a] >= 6)
        if record:
            return rank, nt, won, lp_rec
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
        splits = [("oos", oos_words, 8), ("test", test_words, 4)]
        splits += [(n, ws, 4) for n, ws in extra_splits]
        for split, ws, reps in splits:
            for k, v in winrate(ws).items():
                out[f"{prefix}{split}/win_{k}"] = v
            out[f"{prefix}{split}/win_sample"] = sampled_winrate(ws, grpo_temp, reps)
        model.eval()
        return out

    class Ensemble(nn.Module):
        """Combines members' letter distributions, each optionally divided by a
        temperature first. comb="prob" averages probabilities; comb="logprob"
        averages log-probabilities (a renormalized geometric mean). Returns
        log-probs, so the softmax in winrate recovers the combination. Set-head
        logits are averaged."""

        def __init__(s, members, temps=None, comb="prob"):
            super().__init__()
            s.members = nn.ModuleList(members)
            s.temps = temps or [1.0] * len(members)
            s.comb = comb

        def forward(s, X, POS, SEG, wrong):
            outs = [m(X, POS, SEG, wrong) for m in s.members]
            lp = torch.stack(
                [(o[0].float() / t).log_softmax(-1) for o, t in zip(outs, s.temps)]
            )
            if s.comb == "logprob":
                out = lp.mean(0)
            else:
                out = lp.exp().mean(0).clamp(min=1e-12).log()
            sl = torch.stack([o[1].float() for o in outs]).mean(0)
            return out, sl

    @torch.no_grad()
    def fit_temp(m):
        """Temperature minimizing the member's letter cross-entropy on hidden slots
        of the fixed validation batch (simulated game states of validation words)."""
        X, POS, SEG, wrong, Wt = val_batch[:5]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = m(X, POS, SEG, wrong)
        hid = X == 1
        lg, y = logits[hid].float(), Wt[hid]
        grid = torch.linspace(0.3, 3.0, 55).tolist()
        ces = [F.cross_entropy(lg / t, y).item() for t in grid]
        i = min(range(len(grid)), key=ces.__getitem__)
        return grid[i], ces[i], F.cross_entropy(lg, y).item()

    def ensemble_eval():
        nonlocal model
        runs.reload()
        cache, out = {}, {}
        for gi, group in enumerate(ensemble.split(";")):
            paths = [q.strip() for q in group.split(",") if q.strip()]
            for q in paths:
                if q not in cache:
                    m = build_net(torch.load(q, map_location=dev)).eval()
                    cache[q] = m
            tag = "+".join(q.split("/")[2] for q in paths)
            rules = tuple(eval_rules.split(","))
            temps = None
            for comb in ensemble_combs.split(","):
                base = comb.removeprefix("cal")
                if comb.startswith("cal") and temps is None:
                    fits = [fit_temp(cache[q]) for q in paths]
                    temps = [f[0] for f in fits]
                    print(f"TEMPS {tag} | (T, ce at T, ce at 1): {fits}", flush=True)
                ts = temps if comb.startswith("cal") else None
                model = Ensemble([cache[q] for q in paths], ts, base).eval()
                res = {
                    **{f"val/win_{k}": v for k, v in winrate(val_words, rules).items()},
                    **{f"oos/win_{k}": v for k, v in winrate(oos_words, rules).items()},
                    **{
                        f"{n}/win_{k}": v
                        for n, ws in extra_splits
                        for k, v in winrate(ws, rules).items()
                    },
                    **{
                        f"test/win_{k}": v
                        for k, v in winrate(test_words, rules).items()
                    },
                }
                print(f"ENSEMBLE {tag} [{comb}] | {res}", flush=True)
                for k, v in res.items():
                    run.summary[f"g{gi}/{comb}/{k}"] = v
                run.summary[f"g{gi}/members"] = tag
                out[f"{tag} [{comb}]"] = res
        url = run.url
        run.finish()
        return {"url": url, **out}

    def grpo_loop(bench_steps=0, use_graph=None):
        """bench_steps > 0 (benchmark only): run that many steps with no evals,
        checkpoints or W&B, and return per-step timings."""
        best, best_step, best_mode = -1.0, -1, ""
        ref = build_net(model.state_dict())
        ref.eval().requires_grad_(False)
        model.eval()  # no dropout: the sampling and the updated policy must match
        if graphed is not None and not bench_steps:
            t0 = time.time()
            graphed.precapture(grpo_temp, grpo_words * grpo_group)
            print(
                f"captured {len(graphed.graphs)} rollout graphs in "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )
        t_last, t_roll = time.time(), 0.0
        bt = dict(rollout_s=[], step_s=[])
        for step in range((bench_steps or steps) + 1):
            if bench_steps and step == bench_steps:
                return bt
            if bench_steps:
                torch.cuda.synchronize()
                t_step = time.time()
            elif step % eval_every == 0 or step == steps:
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
            rank, nt, won = play_sample(
                torch.from_numpy(games_np).to(dev), grpo_temp, use_graph=use_graph
            )
            torch.cuda.synchronize()
            t_roll += time.time() - t0
            if bench_steps:
                bt["rollout_s"].append(time.time() - t0)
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
            if bench_steps:
                torch.cuda.synchronize()
                bt["step_s"].append(time.time() - t_step)
                continue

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

    def grpo_benchmark():
        """Eager vs CUDA-graph rollouts (plain and of a compiled forward) on the same
        word batches: steady-state time per rollout, capture/compile time, peak
        memory, a same-uniforms correctness check, a profile of one rollout, then
        grpo_bench GRPO steps each way from the same start."""
        from torch.profiler import ProfilerActivity, profile

        model.eval()
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        brng = np.random.default_rng(seed + 1)
        batches = [
            torch.from_numpy(
                np.repeat(brng.integers(len(train_words), size=grpo_words), grpo_group)
            ).to(dev)
            for _ in range(12)
        ]
        res = {"games_per_rollout": grpo_words * grpo_group}
        modes = [
            ("eager", False),
            ("graph", GraphedPolicy()),
            ("graph_compiled", GraphedPolicy(compiled=True)),
        ]

        for mode, ug in modes:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            m0 = torch.cuda.memory_allocated()
            t0 = time.time()
            if ug:
                ug.precapture(grpo_temp, grpo_words * grpo_group)
                res[f"{mode}/precapture_s"] = time.time() - t0
                res[f"{mode}/precapture_n"] = len(ug.graphs)
                res[f"{mode}/cap_times"] = list(ug.cap_times)
                res[f"{mode}/dynamo_stats"] = dict(
                    torch._dynamo.utils.counters["stats"]
                )
            t0 = time.time()
            play_sample(batches[0], grpo_temp, use_graph=ug)
            torch.cuda.synchronize()
            res[f"{mode}/first_rollout_s"] = time.time() - t0
            for b in batches:  # warm pass: every bucket these batches need
                play_sample(b, grpo_temp, use_graph=ug)
            cap0 = ug.capture_s if ug else 0.0
            ts = []
            for _ in range(2):
                for b in batches:
                    torch.cuda.synchronize()
                    t0 = time.time()
                    play_sample(b, grpo_temp, use_graph=ug)
                    torch.cuda.synchronize()
                    ts.append(time.time() - t0)
            res[f"{mode}/rollout_s_mean"] = float(np.mean(ts))
            res[f"{mode}/rollout_s_median"] = float(np.median(ts))
            res[f"{mode}/rollout_s_min"] = float(np.min(ts))
            res[f"{mode}/peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            res[f"{mode}/peak_mem_above_start_gb"] = (
                torch.cuda.max_memory_allocated() - m0
            ) / 2**30
            if ug:
                res[f"{mode}/capture_s_total"] = ug.capture_s
                res[f"{mode}/capture_s_during_timing"] = ug.capture_s - cap0
                res[f"{mode}/n_graphs"] = len(ug.graphs)
            print(
                mode, {k: v for k, v in res.items() if k.startswith(mode)}, flush=True
            )

        # correctness: the same uniforms through both paths (Gumbel-max), then
        # greedy (all u equal: argmax of logp)
        for mode, ug in modes[1:]:
            for k, kind in enumerate(["sample", "sample", "sample", "greedy"]):
                b = batches[k]
                ugen = torch.Generator(device=dev).manual_seed(100 + k)
                u = torch.rand(NL, len(b), NL, device=dev, generator=ugen)
                if kind == "sample":
                    u = u.clamp(1e-6, 1 - 1e-6)
                else:
                    u = torch.full_like(u, 0.5)
                re_, ne, we, le = play_sample(
                    b, grpo_temp, use_graph=False, u=u, record=True
                )
                rg, ng, wg, lg = play_sample(
                    b, grpo_temp, use_graph=ug, u=u, record=True
                )
                same = (re_ == rg).all(1)  # identical guess sequence
                turn = torch.arange(NL, device=dev)[None]
                # compare log-probs up to the first turn where a game diverged
                first = torch.where(re_ != rg, torch.minimum(re_, rg), NL).min(1).values
                on = turn < torch.minimum(ne, first)[:, None]
                d = (le - lg).abs()[on]
                r = {
                    "games_same_guesses": same.float().mean().item(),
                    "won_equal": (we == wg).float().mean().item(),
                    "win_eager": we.float().mean().item(),
                    "win_graph": wg.float().mean().item(),
                    "max_abs_dlogp": d.max().item(),
                    "mean_abs_dlogp": d.mean().item(),
                }
                res[f"{mode}/check{k}_{kind}"] = r
                print(f"{mode} check {k} {kind}", r, flush=True)

        # where the rollout's time goes: GPU kernel time vs wall time, top kernels
        for mode, ug in modes:
            torch.cuda.synchronize()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as pr:
                t0 = time.time()
                play_sample(batches[1], grpo_temp, use_graph=ug)
                torch.cuda.synchronize()
                wall = time.time() - t0
            ev = [e for e in pr.events() if str(e.device_type).endswith("CUDA")]
            gpu = sum(e.time_range.elapsed_us() for e in ev) / 1e6  # us -> s
            res[f"{mode}/prof_wall_s"] = wall
            res[f"{mode}/prof_kernel_s"] = gpu
            res[f"{mode}/prof_kernels"] = len(ev)
            print(
                f"PROFILE {mode}: wall {wall:.3f}s, kernel time {gpu:.3f}s, "
                f"{len(ev)} kernels",
                flush=True,
            )
            print(
                pr.key_averages().table(sort_by="cuda_time_total", row_limit=12),
                flush=True,
            )

        # full GRPO steps, each way from the same weights, words and seed
        rng_state = np_rng.bit_generator.state
        for mode, ug in modes:
            model.load_state_dict(init_sd)
            opt.state.clear()
            np_rng.bit_generator.state = rng_state
            torch.manual_seed(seed)
            cap0 = ug.capture_s if ug else 0.0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            bt = grpo_loop(bench_steps=grpo_bench, use_graph=ug)
            sk = min(5, len(bt["step_s"]) // 2)  # skip warmup steps
            st, ro = np.array(bt["step_s"][sk:]), np.array(bt["rollout_s"][sk:])
            res[f"{mode}/grpo_steps"] = len(bt["step_s"])
            res[f"{mode}/grpo_step_s_mean"] = float(st.mean())
            res[f"{mode}/grpo_step_s_median"] = float(np.median(st))
            res[f"{mode}/grpo_rollout_s_mean"] = float(ro.mean())
            res[f"{mode}/grpo_rollout_s_median"] = float(np.median(ro))
            res[f"{mode}/grpo_rollout_frac"] = float(ro.sum() / st.sum())
            res[f"{mode}/grpo_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            if ug:
                res[f"{mode}/grpo_capture_s_in_loop"] = ug.capture_s - cap0
                res[f"{mode}/n_graphs_final"] = len(ug.graphs)
            print(
                mode,
                "grpo",
                {k: v for k, v in res.items() if k.startswith(mode + "/grpo")},
                flush=True,
            )
        print("BENCH", res, flush=True)
        return res

    # fixed validation batch of simulated states
    va_x, va_pres = encode(val_words)
    vgen = torch.Generator(device=dev).manual_seed(1234)
    vidx = torch.randint(len(va_x), (8192,), device=dev, generator=vgen)
    val_batch = make_inputs(*word_states(va_x, va_pres, vidx, gen=vgen))

    run = wandb.init(
        project="transformer-hangman-solver",
        name=name,
        config=cfg,
        job_type="train",
        mode="disabled" if grpo_bench else None,
    )
    run.summary["n_params"] = n_params
    run.summary["flops_per_token"] = flops_per_token(P)
    run.summary["grid"] = f"{R}x{P}"
    print("W&B:", run.url, "| params:", f"{n_params:,}", flush=True)

    if grpo_bench:
        assert grpo, "--grpo-bench needs --grpo"
        return grpo_benchmark()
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

        lr = set_lr(step)  # nanochat: a multiplier on each group's peak LR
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
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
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
        **{f"{n}/win_{k}": v for n, ws in extra_splits for k, v in winrate(ws).items()},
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
    grpo_cudagraph: bool = False,
    grpo_cudagraph_compile: bool = False,
    grpo_bench: int = 0,
    backbone: str = "gpt",
    seed: int = 0,
    lr_scale: float = -1.0,
    wd_horizon: int = 0,
    ensemble: str = "",
    eval_rules: str = "mean,pos,set",
    ensemble_combs: str = "prob",
    dataset: str = "nltk",
):
    r = train.remote(
        ensemble=ensemble,
        eval_rules=eval_rules,
        ensemble_combs=ensemble_combs,
        dataset=dataset,
        grpo=grpo,
        grpo_beta=grpo_beta,
        grpo_temp=grpo_temp,
        grpo_eval_reps=grpo_eval_reps,
        grpo_ent=grpo_ent,
        grpo_const_lr=grpo_const_lr,
        grpo_pack_rollout=grpo_pack_rollout,
        grpo_cudagraph=grpo_cudagraph,
        grpo_cudagraph_compile=grpo_cudagraph_compile,
        grpo_bench=grpo_bench,
        backbone=backbone,
        seed=seed,
        lr_scale=lr_scale,
        wd_horizon=wd_horizon,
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
