from miniathanor.datasets import Decontaminator, column_rationale, synthetic
from miniathanor.evaluation.verify import check
from miniathanor.record import Journal, load_state

Q = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips "
    "in May. How many clips did Natalia sell altogether in April and May?"
)


def test_decontam_13gram_and_pairs():
    items = [
        {"id": "dev1", "source": "gsm8k", "question": Q},
        {"id": "s", "source": "synthetic", "question": "What is 12 + 34?", "a": 12, "b": 34},
    ]
    d = Decontaminator(items)
    assert d.match("Question: " + Q.upper() + " Answer: 72") == ["dev1"]
    assert d.match("a totally different word problem about trains and apples") == []
    assert d.match("Question: What is 34 + 12?\nAnswer: 46") == ["pair:12+34"]
    assert d.match("He had 12+34 = <<12+34=46>>46 apples") == []  # no chance collisions
    assert d.scan_rows(["x", Q])["contaminated_rows"] == 1


def test_synthetic_disjoint_and_rationale():
    a = synthetic(60, [2, 3], 1, "a")
    b = synthetic(
        60, [2, 3], 2, "b", exclude={(min(r["a"], r["b"]), max(r["a"], r["b"])) for r in a}
    )
    ka = {(min(r["a"], r["b"]), max(r["a"], r["b"])) for r in a}
    assert not ka & {(min(r["a"], r["b"]), max(r["a"], r["b"])) for r in b}
    assert check(4567, 8989, column_rationale(4567, 8989), 4567 + 8989)["verdict"] == "faithful"


def test_journal_replay_and_lineage(tmp_path):
    j = Journal(tmp_path)
    j.append("operator", "campaign_init", None, goal="g")
    j.append("operator", "campaign_start", None)
    j.append("environment", "job_queued", "job-001", parent="base", max_minutes=5)
    j.append("environment", "job_state", "job-001", state="SUCCESS", duration_seconds=60)
    j.append(
        "environment", "checkpoint_registered", "ckpt-job-001", parents=["base"], job="job-001"
    )
    j.append(
        "environment",
        "checkpoint_registered",
        "ckpt-m",
        parents=["ckpt-job-001", "base"],
        kind="merge",
    )
    s = load_state(tmp_path)
    assert s.campaign["status"] == "open" and s.jobs["job-001"]["state"] == "SUCCESS"
    assert [c["id"] for c in s.lineage("ckpt-m")] == ["ckpt-m", "ckpt-job-001", "base"]
    seqs = [e["seq"] for e in j.entries()]
    assert seqs == list(range(len(seqs)))
