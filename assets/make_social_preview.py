"""Draw assets/social-preview.png. Usage: python make_social_preview.py 79.9% out.png"""

import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

WIN = sys.argv[1] if len(sys.argv) > 1 else "79.7%"
OUT = sys.argv[2]
BG, FG, MUTED, ACC, TILE = "#0d1117", "#e6edf3", "#8b949e", "#3fb950", "#161b22"

fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1280)
ax.set_ylim(0, 640)
ax.axis("off")
mono = {"family": "DejaVu Sans Mono"}

ax.text(
    80, 540, "Hangman Solver", color=FG, fontsize=50, fontweight="bold", va="center"
)
ax.text(
    80,
    478,
    "An ensemble of 5 transformers that plays Hangman",
    color=MUTED,
    fontsize=22,
    va="center",
)

ax.text(80, 350, WIN, color=ACC, fontsize=96, fontweight="bold", va="center")
ax.text(84, 262, "win rate on 10,000 unseen words", color=FG, fontsize=24, va="center")
ax.text(
    84,
    222,
    "6 wrong guesses allowed · trained on the Trexquant word list",
    color=MUTED,
    fontsize=17,
    va="center",
)

# a game in progress: t r a n s f o r m e r with some letters hidden
word, shown = "transformer", set("traeo")
x0, y0, w, h, gap = 680, 400, 42, 58, 6
for i, c in enumerate(word):
    x = x0 + i * (w + gap)
    ax.add_patch(
        FancyBboxPatch(
            (x, y0),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=6",
            fc=TILE,
            ec="#30363d",
            lw=1.5,
        )
    )
    ax.text(
        x + w / 2,
        y0 + h / 2,
        c if c in shown else "_",
        color=FG if c in shown else MUTED,
        fontsize=26,
        ha="center",
        va="center",
        fontweight="bold",
        **mono,
    )
r = fig.canvas.get_renderer()


def label_value(y, label, value, color, size):
    t = ax.text(x0, y, label, color=MUTED, fontsize=16, va="center")
    bb = t.get_window_extent(renderer=r)
    ax.text(
        x0 + bb.width + 12,
        y,
        value,
        color=color,
        fontsize=size,
        va="center",
        fontweight="bold",
        **mono,
    )


label_value(y0 - 40, "wrong guesses:", "i l", "#f85149", 20)
label_value(y0 - 80, "next guess:", "s", ACC, 22)
ax.text(
    80,
    90,
    "nanochat transformer  ·  GRPO fine-tuning  ·  model averaging  ·  trained on Modal H100s",
    color=MUTED,
    fontsize=16,
    va="center",
)
fig.savefig(OUT, facecolor=BG)
print("wrote", OUT)
