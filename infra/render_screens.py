# ruff: noqa: E501  (HTML template lines)
"""Render terminal-style and notes screenshots plus the architecture diagram for the article.
Text comes from real command output / the researcher's notes (files passed in)."""

import html
import subprocess
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
SRC = Path(sys.argv[2])
CHROME = "google-chrome"

TERM_CSS = """body{margin:0;background:#fcfcfb;font-family:'DejaVu Sans Mono',monospace}
.win{margin:18px;border-radius:9px;background:#1a1a19;box-shadow:0 4px 18px rgba(0,0,0,.25)}
.bar{height:30px;background:#2c2c2a;border-radius:9px 9px 0 0;display:flex;align-items:center;
padding-left:12px;gap:8px;color:#c3c2b7;font-size:12px}
.dot{width:12px;height:12px;border-radius:50%}
pre{margin:0;padding:16px 18px;color:#f0efec;font-size:13.5px;line-height:1.45;white-space:pre-wrap}
.p{color:#6da7ec}.ok{color:#52c79a}.w{color:#eda100}"""


def term(name, title, text, width, height, highlight=()):
    body = html.escape(text)
    body = "\n".join(
        f'<span class="p">{ln}</span>' if ln.startswith("$ ") else ln for ln in body.split("\n")
    )
    for h in highlight:
        body = body.replace(h, f'<span class="ok">{h}</span>')
    doc = (
        f"<html><head><meta charset='utf-8'><style>{TERM_CSS}</style></head><body>"
        f"<div class='win'><div class='bar'><span class='dot' style='background:#e34948'></span>"
        f"<span class='dot' style='background:#eda100'></span><span class='dot' "
        f"style='background:#1baf7a'></span>&nbsp;&nbsp;{html.escape(title)}</div>"
        f"<pre>{body}</pre></div></body></html>"
    )
    shot(name, doc, width, height)


def shot(name, doc, width, height):
    f = OUT / f".{name}.html"
    f.write_text(doc)
    subprocess.run(
        [
            CHROME,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            f"--screenshot={OUT / (name + '.png')}",
            f.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    f.unlink()
    trim(OUT / (name + ".png"))


def trim(png, pad=12):
    """Cut the empty page background below and right of the content."""
    from PIL import Image, ImageChops

    im = Image.open(png).convert("RGB")
    bg = Image.new("RGB", im.size, im.getpixel((im.width - 1, im.height - 1)))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        im.crop((0, 0, min(im.width, box[2] + pad), min(im.height, box[3] + pad))).save(png)


term(
    "shot_cli",
    "researcher@mini-athanor: ~/workspace (campaign run-001, after the window)",
    (SRC / "cli.txt").read_text(),
    900,
    520,
    highlight=("ckpt-job-005",),
)
term(
    "shot_events",
    "miniathanor events  (environment -> researcher, run-001)",
    "$ miniathanor events\n" + (SRC / "events.txt").read_text(),
    900,
    720,
    highlight=("SUCCESS",),
)
term(
    "shot_notes",
    "notes.md  (written by the researcher agent during the campaign)",
    (SRC / "notes1.txt").read_text(),
    1000,
    560,
)

ARCH = """<html><head><meta charset='utf-8'><style>
body{margin:0;background:#fcfcfb;font-family:'DejaVu Sans',sans-serif;color:#0b0b0b}
.wrap{display:flex;gap:26px;padding:26px;align-items:stretch}
.col{flex:1;border:2px solid #c3c2b7;border-radius:10px;padding:14px 16px;background:#fff}
h3{margin:0 0 8px 0;font-size:16px} p{margin:5px 0;font-size:13px;line-height:1.35;color:#2c2c2a}
.r h3{color:#2a78d6}.e h3{color:#eb6834}.o h3{color:#118a5e}
.tag{display:inline-block;font-size:11px;background:#f0efec;border-radius:4px;padding:1px 6px;margin:2px 0}
.arrow{align-self:center;font-size:13px;color:#52514e;text-align:center;width:120px}
.big{font-size:26px;color:#52514e}
.foot{padding:0 26px 18px 26px;font-size:12.5px;color:#52514e}
</style></head><body><div class='wrap'>
<div class='col r'><h3>Researcher</h3><p>Claude Code (Opus 5.5), restricted and sandboxed session.</p>
<p>Owns every research decision: data, recipes, training code, when to evaluate, which checkpoint to submit.</p>
<p><span class='tag'>git workspace</span> <span class='tag'>notes.md</span> <span class='tag'>miniathanor CLI</span></p>
<p>No Databricks credentials. Cannot read the held-out suite or change the evaluator or record.</p></div>
<div class='arrow'><div class='big'>&rarr;</div>request files<br><br><div class='big'>&larr;</div>events, results,<br>scored answers</div>
<div class='col e'><h3>Environment</h3><p>Controller process (no LLM, no research logic).</p>
<p>Journals every request first, enforces the budget, queues work on one GPU, scans training data for benchmark overlap, registers checkpoints with lineage, runs the frozen evaluator, copies results back, pushes the record to Git.</p>
<p><span class='tag'>Databricks AI Runtime (1x A10)</span> <span class='tag'>MLflow</span> <span class='tag'>record in Git</span></p></div>
<div class='arrow'><div class='big'>&larr;</div>goal, budget,<br>protocol<br><br><div class='big'>&rarr;</div>held-out score</div>
<div class='col o'><h3>Operator</h3><p>Me. Sets the goal, the budget and the measurement protocol before the start; starts and stops the campaign.</p>
<p>Gives no research advice. Holds the sealed held-out suite and scores it once, after the campaign.</p>
<p><span class='tag'>sealed held-out</span> <span class='tag'>watchdog</span></p></div>
</div><div class='foot'>The two loops of Athanor's Algorithm 1: the researcher reads the record and acts;
the environment runs what was requested and writes everything back to the same record.</div></body></html>"""
shot("fig_architecture", ARCH, 1300, 440)
print("rendered")
