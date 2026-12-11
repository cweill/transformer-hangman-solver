"""Draw assets/pipeline.svg: how the models are built, in the style of how-it-works.svg.

Usage: python assets/make_pipeline.py assets/pipeline.svg
"""

import sys

STEPS = [
    ("Trexquant words", "227,300 words"),
    ("Simulated games", "on the GPU"),
    ("Training", "nanochat transformer,\n24k steps × 5 seeds"),
    ("GRPO", "self-play on win/loss,\n2,000 steps"),
    ("Averaging", "rescale each model,\naverage log-probs"),
]

W, H = 800, 168
FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

out = []
add = out.append
add(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">'
)
add("<title id='t'>How the models are built</title>")
add(
    "<desc id='d'>"
    + "; then ".join(f"{a}: {b.replace(chr(10), ' ')}" for a, b in STEPS)
    + ".</desc>"
)
add(
    """<style>
  .bg{fill:#ffffff} .card{fill:#f9f9f9;stroke:#e3e3e3} .key{fill:#257de0}
  .t1{fill:#191919} .t2{fill:#666666} .keyt{fill:#ffffff} .keys{fill:#e6f0fc}
  .arrow{stroke:#9c9c9c;stroke-width:2;fill:none} .head{fill:#9c9c9c}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919} .card{fill:#0b0b0b;stroke:#333333} .key{fill:#338ced}
    .t1{fill:#efefef} .t2{fill:#9c9c9c} .keyt{fill:#0b0b0b} .keys{fill:#0b0b0b}
  }
</style>"""
)
add(f'<rect class="bg" width="{W}" height="{H}" rx="12"/>')


def text(x, y, s, cls="t1", size=14, weight=400):
    add(
        f'<text x="{x}" y="{y}" class="{cls}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="middle">{s}</text>'
    )


text(W / 2, 32, "How the models are built", size=16, weight=600)
n = len(STEPS)
bw, gap, by, bh = 136, 24, 56, 84
x0 = (W - (n * bw + (n - 1) * gap)) / 2
for i, (title, sub) in enumerate(STEPS):
    x = x0 + i * (bw + gap)
    key = title == "Training"  # the transformer, as in how-it-works.svg
    add(
        f'<rect class="{"key" if key else "card"}" x="{x}" y="{by}" '
        f'width="{bw}" height="{bh}" rx="8"/>'
    )
    text(x + bw / 2, by + 30, title, cls="keyt" if key else "t1", size=14, weight=600)
    for j, line in enumerate(sub.split("\n")):
        text(x + bw / 2, by + 52 + j * 16, line, cls="keys" if key else "t2", size=12)
    if i < n - 1:
        ax, ay = x + bw + 4, by + bh / 2
        add(f'<path class="arrow" d="M{ax} {ay} H{ax + gap - 14}"/>')
        add(
            f'<path class="head" d="M{ax + gap - 15} {ay - 6} L{ax + gap - 15} {ay + 6} '
            f'L{ax + gap - 7} {ay} Z"/>'
        )

add("</svg>")
with open(sys.argv[1] if len(sys.argv) > 1 else "pipeline.svg", "w") as f:
    f.write("\n".join(out) + "\n")
