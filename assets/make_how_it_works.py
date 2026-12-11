"""Draw assets/how-it-works.svg: how the player picks one guess.

The probabilities are illustrative, not model output; the figure says so.
Usage: python assets/make_how_it_works.py assets/how-it-works.svg
"""

import sys

WORD = "transformer"
REVEALED = set("traoe")  # letters already guessed right
WRONG = ["i", "l"]
# illustrative top letters per hidden slot (1-based slot -> [(letter, p)])
SLOTS = {
    4: [("n", 0.62), ("s", 0.14), ("c", 0.08)],
    5: [("s", 0.48), ("n", 0.12), ("c", 0.10)],
    6: [("f", 0.35), ("p", 0.20), ("s", 0.08)],
    9: [("m", 0.40), ("p", 0.15), ("d", 0.10)],
}
# full illustrative per-slot probabilities for the letters shown in the average
FULL = {
    "n": [0.62, 0.12, 0.02, 0.03],
    "s": [0.14, 0.48, 0.08, 0.02],
    "m": [0.01, 0.03, 0.05, 0.40],
    "f": [0.01, 0.06, 0.35, 0.02],
    "p": [0.02, 0.05, 0.20, 0.15],
}
AVG = sorted(((c, sum(v) / len(v)) for c, v in FULL.items()), key=lambda x: -x[1])
GUESS = AVG[0][0]

W, H = 800, 580
SCALE = 0.65  # one bar scale for every panel: a full bar is 0.65
FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

out = []
add = out.append
add(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">'
)
add("<title id='t'>How the player picks one guess</title>")
add(
    "<desc id='d'>Board t r a _ _ _ o r _ e r with wrong guesses i and l goes into the "
    "transformer, which gives letter probabilities for each of the four hidden slots. "
    f"Averaging over the slots ranks n first, so the player guesses {GUESS}. "
    "Probabilities are illustrative.</desc>"
)
add(
    """<style>
  .bg{fill:#ffffff} .card{fill:#f9f9f9;stroke:#e3e3e3}
  .t1{fill:#191919} .t2{fill:#666666}
  .tile{fill:#ffffff;stroke:#c9c9c9} .hid{fill:#ffffff;stroke:#257de0;stroke-width:2}
  .bar{fill:#84b9f3} .pick{fill:#1b64be} .track{fill:#efefef}
  .arrow{stroke:#9c9c9c;stroke-width:2;fill:none} .head{fill:#9c9c9c}
  .model{fill:#257de0} .modelt{fill:#ffffff}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919} .card{fill:#0b0b0b;stroke:#333333}
    .t1{fill:#efefef} .t2{fill:#9c9c9c}
    .tile{fill:#191919;stroke:#4a4a4a} .hid{fill:#191919;stroke:#338ced}
    .bar{fill:#1757ac} .pick{fill:#6aabf1} .track{fill:#2a2a2a}
    .model{fill:#338ced} .modelt{fill:#0b0b0b}
  }
</style>"""
)
add(f'<rect class="bg" width="{W}" height="{H}" rx="12"/>')


def text(x, y, s, cls="t1", size=14, anchor="start", weight=400, font=FONT):
    add(
        f'<text x="{x}" y="{y}" class="{cls}" font-family="{font}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
    )


def arrow(x, y1, y2):
    add(f'<path class="arrow" d="M{x} {y1} V{y2 - 8}"/>')
    add(f'<path class="head" d="M{x - 6} {y2 - 9} L{x + 6} {y2 - 9} L{x} {y2} Z"/>')


def bar(x, y, w, frac, cls="bar", h=14):
    add(f'<rect class="track" x="{x}" y="{y}" width="{w}" height="{h}" rx="4"/>')
    add(
        f'<rect class="{cls}" x="{x}" y="{y}" width="{max(w * frac, 4):.1f}" height="{h}" rx="4"/>'
    )


# 1. board
text(32, 40, "1. The board", weight=600, size=16)
tw, gap = 44, 8
bx = (W - (len(WORD) * (tw + gap) - gap)) // 2
for i, c in enumerate(WORD):
    x = bx + i * (tw + gap)
    hidden = c not in REVEALED
    add(
        f'<rect class="{"hid" if hidden else "tile"}" x="{x}" y="58" width="{tw}" height="52" rx="6"/>'
    )
    text(
        x + tw / 2,
        93,
        "_" if hidden else c,
        size=24,
        anchor="middle",
        weight=600,
        font=MONO,
    )
    if hidden:
        text(x + tw / 2, 128, f"slot {i + 1}", cls="t2", size=12, anchor="middle")
text(
    W / 2,
    152,
    "wrong guesses: " + " ".join(WRONG),
    cls="t2",
    size=14,
    anchor="middle",
    font=MONO,
)

# 2. model
arrow(W / 2, 160, 184)
add(f'<rect class="model" x="{W / 2 - 110}" y="186" width="220" height="40" rx="8"/>')
text(W / 2, 211, "transformer", cls="modelt", size=16, anchor="middle", weight=600)
arrow(W / 2, 228, 252)

# 3. per-slot probabilities
text(32, 274, "2. Letter probabilities at each hidden slot", weight=600, size=16)
pw, pg = 172, 16
px0 = (W - (4 * pw + 3 * pg)) // 2
for k, (slot, top) in enumerate(SLOTS.items()):
    x = px0 + k * (pw + pg)
    add(f'<rect class="card" x="{x}" y="288" width="{pw}" height="104" rx="8"/>')
    text(x + 12, 308, f"slot {slot}", cls="t2", size=12)
    for j, (c, p) in enumerate(top):
        y = 320 + j * 22
        text(x + 14, y + 12, c, size=14, weight=600, font=MONO)
        bar(x + 32, y, pw - 84, p / SCALE, cls="pick" if c == GUESS else "bar")
        text(
            x + pw - 12, y + 12, f"{p:.2f}", cls="t2", size=12, anchor="end", font=MONO
        )

arrow(W / 2, 398, 422)

# 4. average and guess
text(
    32,
    444,
    "3. Average over the hidden slots; guess the top letter",
    weight=600,
    size=16,
)
ax, aw = 200, 400
for j, (c, p) in enumerate(AVG):
    y = 458 + j * 18
    pick = c == GUESS
    text(
        ax - 14,
        y + 11,
        c,
        size=13,
        weight=700 if pick else 600,
        anchor="end",
        font=MONO,
    )
    bar(ax, y, aw, p / SCALE, cls="pick" if pick else "bar", h=12)
    text(ax + aw + 10, y + 11, f"{p:.3f}", cls="t2", size=12, font=MONO)
text(ax + aw + 60, 469, f"→ guess {GUESS}", size=15, weight=700)
text(W - 16, H - 12, "Probabilities are illustrative.", cls="t2", size=12, anchor="end")

add("</svg>")
with open(sys.argv[1] if len(sys.argv) > 1 else "how-it-works.svg", "w") as f:
    f.write("\n".join(out) + "\n")
