"""Draw assets/training-data.svg: how training examples are made, and the masks.

Mirrors modal_train.py: word_states (noisy frequency-ordered games, one random turn),
layout (several words packed per row, positions restart per word), the segment
attention mask, and the losses (cross-entropy at hidden slots only, plus a per-word
head for which unguessed letters are in the word). Real rows have 32 slots; the
example row has 12.
Usage: python assets/make_training_data.py assets/training-data.svg
"""

import sys

WORD = "planet"
ORDER = ["e", "a", "r", "i", "t", "o"]  # noisy frequency order (illustrative)
PICK = 5  # the sampled turn: after 5 guesses

# packed row: word A = planet at turn 5, word B = cat after guessing e (miss), a
A_BOARD, A_WRONG = "__a_et", ["r", "i"]
B_WORD, B_BOARD, B_WRONG = "cat", "_a_", ["e"]
PAD = 3
ROW = list(A_BOARD) + list(B_BOARD) + ["."] * PAD
SEGS = ["A"] * 6 + ["B"] * 3 + [None] * PAD
TRUE = list(WORD) + list(B_WORD) + [None] * PAD
POS = list(range(6)) + list(range(3)) + [None] * PAD

W, H = 800, 942
FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

out = []
add = out.append
add(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">'
)
add("<title id='t'>How training examples are made</title>")
add(
    "<desc id='d'>1. A game is simulated on a training word, planet: letters are guessed "
    "in a noisy frequency order (e, a, r, i, t, ...) until 6 misses or solved, and one turn "
    "is sampled: board _ _ a _ e t with wrong guesses r and i. "
    "2. Several sampled states are packed into one row: _ _ a _ e t, then _ a _ (cat, wrong "
    "guess e), then padding. Positions restart for each word, and each word's wrong guesses "
    "are added to its slots. The loss is taken only at hidden slots, whose targets are p, l, "
    "n and c, t; a second head predicts which unguessed letters are in each word. "
    "3. The attention mask lets each slot attend to every slot of its own word, in both "
    "directions, and to nothing else; padding attends only to itself.</desc>"
)
add(
    """<style>
  .bg{fill:#ffffff} .card{fill:#f9f9f9;stroke:#e3e3e3}
  .t1{fill:#191919} .t2{fill:#666666} .tb{fill:#1b64be}
  .tile{fill:#ffffff;stroke:#c9c9c9} .hid{fill:#ffffff;stroke:#257de0;stroke-width:2}
  .pad{fill:#efefef;stroke:#e3e3e3} .sel{fill:#e6f0fc;stroke:#257de0}
  .ans{fill:#f9f9f9;stroke:#9c9c9c;stroke-dasharray:3 2}
  .on{fill:#257de0} .off{fill:#efefef} .padon{fill:#9c9c9c}
  .brk{stroke:#9c9c9c;stroke-width:1.5;fill:none}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919} .card{fill:#0b0b0b;stroke:#333333}
    .t1{fill:#efefef} .t2{fill:#9c9c9c} .tb{fill:#6aabf1}
    .tile{fill:#191919;stroke:#4a4a4a} .hid{fill:#191919;stroke:#338ced}
    .pad{fill:#2a2a2a;stroke:#333333} .sel{fill:#10263f;stroke:#338ced}
    .ans{fill:#0b0b0b;stroke:#666666;stroke-dasharray:3 2}
    .on{fill:#338ced} .off{fill:#2a2a2a} .padon{fill:#666666}
  }
</style>"""
)
add(f'<rect class="bg" width="{W}" height="{H}" rx="12"/>')


def text(x, y, s, cls="t1", size=14, anchor="start", weight=400, font=FONT):
    add(
        f'<text x="{x}" y="{y}" class="{cls}" font-family="{font}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
    )


def tile(x, y, w, h, ch, cls, size=18):
    add(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="5"/>')
    if ch:
        text(
            x + w / 2,
            y + h / 2 + size * 0.35,
            ch,
            size=size,
            anchor="middle",
            weight=600,
            font=MONO,
        )


# ---- 1. simulate a game ----
text(32, 40, f"1. Simulate a game on a training word: {WORD}", weight=600, size=16)
text(
    32,
    62,
    "Letters are guessed in letter-frequency order with random noise, until 6 misses or solved.",
    cls="t2",
    size=13,
)
text(
    32,
    80,
    "One turn of the game is sampled as the training example.",
    cls="t2",
    size=13,
)
cx = {"turn": 60, "guess": 120, "board": 190, "wrong": 420}
# the answer, which the guesser plays against but the model never sees
ya = 100
text(cx["board"] - 12, ya + 17, "hidden word", cls="t2", size=12, anchor="end")
for j, c in enumerate(WORD):
    tile(cx["board"] + j * 28, ya, 24, 24, c, "ans", size=14)
text(cx["wrong"], ya + 17, "(not shown to the model)", cls="t2", size=12)
y0 = 150
for k, h in [
    ("turn", "turn"),
    ("guess", "guess"),
    ("board", "board"),
    ("wrong", "wrong guesses"),
]:
    text(
        cx[k],
        y0,
        h,
        cls="t2",
        size=12,
        anchor="start" if k in ("board", "wrong") else "middle",
    )
guessed, wrong = set(), []
rows = [(0, None)] + [(i + 1, c) for i, c in enumerate(ORDER)]
for r, (turn, g) in enumerate(rows):
    if g:
        guessed.add(g)
        if g not in WORD:
            wrong.append(g)
    y = y0 + 14 + r * 30
    if turn == PICK:
        add(f'<rect class="sel" x="36" y="{y - 3}" width="520" height="30" rx="6"/>')
        text(570, y + 17, "← sampled turn", cls="tb", size=13, weight=600)
    text(cx["turn"], y + 17, str(turn), size=13, anchor="middle", font=MONO)
    if g:
        miss = g not in WORD
        text(
            cx["guess"],
            y + 17,
            g + (" ✗" if miss else " ✓"),
            cls="t2" if miss else "t1",
            size=13,
            anchor="middle",
            font=MONO,
        )
    for j, c in enumerate(WORD):
        shown = c in guessed
        tile(
            cx["board"] + j * 28,
            y,
            24,
            24,
            c if shown else "_",
            "tile" if shown else "hid",
            size=14,
        )
    text(
        cx["wrong"],
        y + 17,
        " ".join(wrong) if wrong else "—",
        cls="t2",
        size=13,
        font=MONO,
    )
text(cx["turn"], y0 + 14 + len(rows) * 30 + 8, "…", cls="t2", size=14, anchor="middle")

# ---- 2. pack into a row ----
y2 = y0 + 14 + len(rows) * 30 + 52
text(
    32,
    y2,
    "2. Pack several sampled games into one row; predict only the hidden letters",
    weight=600,
    size=16,
)
tw, tg = 48, 6
rx0 = (W - (len(ROW) * (tw + tg) - tg)) // 2
ty = y2 + 40
text(rx0 - 12, ty + 30, "input", cls="t2", size=12, anchor="end")
text(rx0 - 12, ty + 70, "position", cls="t2", size=12, anchor="end")
text(rx0 - 12, ty + 100, "target", cls="t2", size=12, anchor="end")
for i, ch in enumerate(ROW):
    x = rx0 + i * (tw + tg)
    if SEGS[i] is None:
        tile(x, ty, tw, 44, "", "pad")
        text(x + tw / 2, ty + 100, "–", cls="t2", size=13, anchor="middle", font=MONO)
        continue
    hidden = ch == "_"
    tile(x, ty, tw, 44, ch, "hid" if hidden else "tile", size=20)
    text(
        x + tw / 2, ty + 70, str(POS[i]), cls="t2", size=13, anchor="middle", font=MONO
    )
    if hidden:
        text(
            x + tw / 2,
            ty + 100,
            TRUE[i],
            cls="tb",
            size=16,
            anchor="middle",
            weight=700,
            font=MONO,
        )
    else:
        text(x + tw / 2, ty + 100, "–", cls="t2", size=13, anchor="middle", font=MONO)


def bracket(i0, i1, label):
    xa, xb = rx0 + i0 * (tw + tg), rx0 + i1 * (tw + tg) + tw
    yb = ty - 8
    add(f'<path class="brk" d="M{xa} {yb + 4} V{yb} H{xb} V{yb + 4}"/>')
    text((xa + xb) / 2, yb - 6, label, cls="t2", size=12, anchor="middle")


bracket(0, 5, f"word A = {WORD} · wrong guesses {' '.join(A_WRONG)} added to each slot")
bracket(6, 8, f"word B = {B_WORD} · wrong: {' '.join(B_WRONG)}")
bracket(9, 11, "padding")
text(
    32,
    ty + 136,
    "The loss is cross-entropy at the hidden slots only (blue targets). A second head predicts, per word,",
    cls="t2",
    size=13,
)
text(
    32,
    ty + 154,
    "which unguessed letters are in it: A → p l n, B → c t.",
    cls="t2",
    size=13,
)

# ---- 3. attention mask ----
y3 = ty + 200
text(32, y3, "3. Attention mask", weight=600, size=16)
cs = 16
mx, my = 130, y3 + 40
n = len(ROW)
groups = [(f"A ({WORD})", 0, 6), (f"B ({B_WORD})", 6, 9), ("pad", 9, 12)]
for name, a, b in groups:
    text(mx + (a + b) * cs / 2, my - 10, name, cls="t2", size=11, anchor="middle")
    text(mx - 8, my + (a + b) * cs / 2 + 4, name, cls="t2", size=11, anchor="end")
for qi in range(n):
    for ki in range(n):
        if SEGS[qi] is None:
            cls = "padon" if qi == ki else "off"
        else:
            cls = "on" if SEGS[qi] == SEGS[ki] else "off"
        add(
            f'<rect class="{cls}" x="{mx + ki * cs + 1}" y="{my + qi * cs + 1}" width="{cs - 2}" height="{cs - 2}" rx="2"/>'
        )
text(
    mx + n * cs / 2,
    my + n * cs + 18,
    "key (attended to)",
    cls="t2",
    size=12,
    anchor="middle",
)
add(
    f'<text x="{mx - 70}" y="{my + n * cs / 2}" class="t2" font-family="{FONT}" font-size="12" '
    f'text-anchor="middle" transform="rotate(-90 {mx - 70} {my + n * cs / 2})">query</text>'
)
lx = mx + n * cs + 48
for k, line in enumerate(
    [
        "Each slot attends to every slot of its own word,",
        "in both directions, and to nothing else.",
        "",
        "Words in the same row cannot see each other, so",
        "packing changes nothing but speed.",
        "",
        "Padding attends only to itself, and its outputs",
        "are ignored.",
    ]
):
    if line:
        text(lx, my + 14 + k * 20, line, cls="t2", size=13)
add(f'<rect class="on" x="{lx}" y="{my + 172}" width="14" height="14" rx="2"/>')
text(lx + 22, my + 184, "can attend", cls="t2", size=12)
add(f'<rect class="off" x="{lx + 110}" y="{my + 172}" width="14" height="14" rx="2"/>')
text(lx + 132, my + 184, "blocked", cls="t2", size=12)
text(
    W - 16,
    H - 12,
    "Guess order illustrative; real rows have 32 slots.",
    cls="t2",
    size=12,
    anchor="end",
)

add("</svg>")
with open(sys.argv[1] if len(sys.argv) > 1 else "training-data.svg", "w") as f:
    f.write("\n".join(out) + "\n")
