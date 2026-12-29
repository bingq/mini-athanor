import yaml

from miniathanor.config import Campaign, budget_report, can_launch
from miniathanor.record import Journal, load_state


def camp(tmp_path, **budget):
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"budget": {"max_gpu_hours": 1, **budget}})
    )
    return Campaign.load(tmp_path)


def test_realistic_reservation_and_retry_allowance(tmp_path):
    c = camp(tmp_path)
    j = Journal(c.record)
    j.append("operator", "campaign_init", None)
    j.append("operator", "campaign_start", None)
    j.append("environment", "eval_queued", "eval-001", max_minutes=20)
    j.append("environment", "eval_state", "eval-001", state="SUCCESS", duration_seconds=2400)
    j.append("environment", "eval_queued", "eval-002", max_minutes=20)
    st = load_state(c.record)
    # 0.667 h used; reserving the full 20 min would exceed 1 h, but the longest real eval took
    # 40 min... so the cap stays at 20 min and the launch is refused
    assert not can_launch(c, st, 20, kind="eval")[0]
    j.append("environment", "eval_state", "eval-001", state="SUCCESS", duration_seconds=1800)
    st = load_state(c.record)  # longest real eval now 30 min -> reserve 20 (cap); used 0.5 h
    assert can_launch(c, st, 20, kind="eval")[0]
    j.append("environment", "job_queued", "job-001", max_minutes=30)
    j.append("environment", "job_queued", "job-002", max_minutes=30, retry_of="job-001")
    assert budget_report(c, load_state(c.record))["training_jobs_used"] == 1


def test_small_eval_fits_when_history_is_short(tmp_path):
    c = camp(tmp_path)
    j = Journal(c.record)
    j.append("operator", "campaign_start", None)
    j.append("environment", "job_queued", "job-001", max_minutes=60)
    j.append("environment", "job_state", "job-001", state="SUCCESS", duration_seconds=2160)
    j.append("environment", "eval_queued", "eval-001", max_minutes=20)
    j.append("environment", "eval_state", "eval-001", state="SUCCESS", duration_seconds=360)
    st = load_state(c.record)  # used 0.7 h; full 20-min reservation would exceed; 7.5 min fits
    assert not can_launch(c, st, 20)[0]
    assert can_launch(c, st, 20, kind="eval")[0]
