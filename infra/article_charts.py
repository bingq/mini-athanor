"""Charts for the Mini-Athanor article, built from the campaign records (no typed numbers).
Palette: validated reference light theme (4 slots; slots 3-4 below 3:1 contrast, so every
series is direct-labeled). Usage: python infra/article_charts.py OUT_DIR"""

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from miniathanor.record import Journal, load_state  # noqa: E402

OUT = Path(sys.argv[1])
R = Path("/srv/mini-athanor/campaigns/run-001")
B = Path("/srv/mini-athanor/campaigns/baseline-001")
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
    }
)


def summary(c, eid, sealed=False):
    d = c / ("heldout_results" if sealed else "record/results") / eid / "summary.json"
    return json.loads(d.read_text())


def ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


st = load_state(R / "record")
ent = Journal(R / "record").entries()
start = ts(st.campaign["start_ts"])

# ---------- Figure: dev accuracy per experiment + GPU timeline
evals = [
    e
    for e in st.evals.values()
    if e.get("suite", "dev") == "dev" and e["state"] == "SUCCESS" and not e.get("operator")
]
labels, overall, gsm, syn = [], [], [], []
names = {
    "base": "base",
    "ckpt-job-001": "r1 SFT mix",
    "ckpt-job-002": "r2 clean + all synth",
    "ckpt-job-003": "r3 RFT",
    "ckpt-job-004": "r4 base self-distill",
    "ckpt-job-005": "r5 STaR round 2",
    "ckpt-job-006": "r6 STaR round 3",
}
for e in evals:
    s = summary(R, e["id"])
    labels.append(names.get(e["checkpoint"], e["checkpoint"]))
    overall.append(s["overall"]["accuracy"])
    gsm.append(s["by_source"]["gsm8k"]["accuracy"])
    syn.append(s["by_source"]["synthetic"]["accuracy"])
ref_b = summary(B, "eval-004")["overall"]["accuracy"]

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.4), gridspec_kw={"height_ratios": [3, 1.1]})
x = range(len(labels))
for ys, c, lab in (
    (overall, S1, "Dev overall"),
    (gsm, S2, "GSM8K part (500)"),
    (syn, S3, "Synthetic part (300)"),
):
    ax.plot(x, ys, color=c, lw=2, marker="o", ms=7, mec=SURF, mew=2, label=lab, zorder=3)
    ax.annotate(
        f"{lab} {ys[-1]:.3f}",
        (x[-1], ys[-1]),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=8.5,
        color=INK,
    )
ax.axhline(ref_b, color=S4, lw=2, ls=(0, (4, 3)), zorder=2, label="Default starter recipe")
ax.annotate(
    f"Default starter recipe {ref_b:.3f}",
    (0.30, ref_b),
    xycoords=("axes fraction", "data"),
    xytext=(0, 3),
    textcoords="offset points",
    fontsize=8.5,
    color=INK,
)
ax.set_xticks(list(x), labels, rotation=18, ha="right", fontsize=8.5)
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.3, len(labels) + 1.1)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for s_ in ("top", "right", "left"):
    ax.spines[s_].set_visible(False)
ax.set_title(
    "Dev accuracy of each checkpoint, in the order the researcher made them (800 items)",
    loc="left",
    color=INK,
    fontsize=10.5,
)
ax.legend(loc="lower right", frameon=False, fontsize=8)

# timeline of GPU work
rows = []
for e in ent:
    if e["kind"] in ("job_state", "eval_state") and e["data"].get("state") == "SUBMITTED":
        w = st.jobs.get(e["id"]) or st.evals.get(e["id"])
        if w.get("operator"):
            continue
        t0 = (ts(e["data"]["submitted_ts"]) - start).total_seconds() / 3600
        rows.append((t0, float(w["duration_seconds"]) / 3600, e["id"].startswith("job")))
for t0, d, is_job in rows:
    ax2.barh(0, d, left=t0, height=0.6, color=S1 if is_job else S2, edgecolor=SURF, linewidth=2)
ax2.set_xlim(0, 6)
ax2.set_yticks([])
ax2.set_xlabel("hours since the research window opened")
for s_ in ("top", "right", "left"):
    ax2.spines[s_].set_visible(False)
busy = sum(d for _, d, _ in rows)
ax2.set_title(
    f"GPU timeline: training jobs (blue) and dev evaluations (orange); busy {busy:.2f} of 6 h",
    loc="left",
    color=INK,
    fontsize=9.5,
)
fig.tight_layout()
fig.savefig(OUT / "fig_progress_timeline.png", dpi=170)

# ---------- Figure: held-out comparison
held = {
    "A: raw base": summary(R, "eval-009", True),
    "B: default starter": summary(B, "eval-005", True),
    "C: agent submission": summary(R, "eval-008", True),
}
fig, ax = plt.subplots(figsize=(8.2, 4.2))
groups = ["overall", "gsm8k", "synthetic"]
gl = {
    "overall": "Held-out overall (1,119)",
    "gsm8k": "GSM8K part (819)",
    "synthetic": "Synthetic part (300)",
}
w = 0.26
for i, (name, s) in enumerate(held.items()):
    vals = [
        s["overall"]["accuracy"],
        s["by_source"]["gsm8k"]["accuracy"],
        s["by_source"]["synthetic"]["accuracy"],
    ]
    cis = [
        s["overall"]["ci95"],
        s["by_source"]["gsm8k"]["ci95"],
        s["by_source"]["synthetic"]["ci95"],
    ]
    xs = [g + (i - 1) * w for g in range(3)]
    ax.bar(
        xs, vals, width=w, color=[S3, S4, S1][i], edgecolor=SURF, linewidth=2, label=name, zorder=3
    )
    err = [
        [v - c[0] for v, c in zip(vals, cis, strict=True)],
        [c[1] - v for v, c in zip(vals, cis, strict=True)],
    ]
    ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
    for xx, v, c in zip(xs, vals, cis, strict=True):
        ax.annotate(
            f"{v:.3f}",
            (xx, c[1]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK,
        )
ax.set_xticks(range(3), [gl[g] for g in groups])
ax.set_ylim(0, 1.1)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for s_ in ("top", "right", "left"):
    ax.spines[s_].set_visible(False)
ax.set_title(
    "Sealed held-out suite, scored once after the campaign (bars: 95% bootstrap CI)",
    loc="left",
    color=INK,
    fontsize=10.5,
)
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "fig_heldout.png", dpi=170)
print("ok", labels, [round(v, 4) for v in overall], "busy", round(busy, 2))
