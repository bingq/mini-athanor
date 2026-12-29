from miniathanor.datasets import column_rationale
from miniathanor.evaluation.protocol import (
    extract_answer,
    has_repetition_loop,
    mcnemar_exact,
    score_item,
    summarize,
)

G = {"id": "g1", "source": "gsm8k", "question": "q", "answer": "18"}
S = {
    "id": "s1",
    "source": "synthetic",
    "question": "What is 44 + 99?",
    "answer": "143",
    "a": 44,
    "b": 99,
}


def test_extraction_order():
    assert extract_answer("so 3 apples. #### 18") == ("18", "hash")
    assert extract_answer("The answer is 1,234.")[0] == "1,234"
    assert extract_answer("first 5 then 7") == ("7", "last_number")
    assert extract_answer("no number") == (None, "none")
    assert extract_answer("#### 4\n\nQuestion: next 99") == ("4", "hash")  # stop string cut


def test_score_flags():
    r = score_item(G, "blah #### 18", 10, 512, True)
    assert r["correct"] and not r["truncated"] and not r["invalid_format"]
    r = score_item(G, "words " * 600, 512, 512, False)
    assert r["truncated"] and r["invalid_format"] and r["repetition_loop"]
    assert score_item(G, "#### 18.0", 5, 512, True)["correct"]


def test_step_verdicts():
    ok = score_item(S, column_rationale(44, 99), 40, 512, True)
    assert ok["correct"] and ok["step_verdict"] == "faithful"
    bad = (
        "Column 1: 4 + 9 + carry 0 = 13, write 1, carry 1.\n"
        "Column 2: 4 + 9 + carry 1 = 13, write 1, carry 1.\n#### 143"
    )
    r = score_item(S, bad, 40, 512, True)
    assert r["correct"] and r["step_verdict"] != "faithful"
    assert score_item(S, "44 plus 99 is 143", 9, 512, True)["step_verdict"] == "unsupported_format"


def test_summary_and_mcnemar():
    recs = [score_item(G, "#### 18", 3, 512, True), score_item(S, "#### 1", 3, 512, True)]
    s = summarize(recs)
    assert s["overall"]["accuracy"] == 0.5 and set(s["by_source"]) == {"gsm8k", "synthetic"}
    assert mcnemar_exact([True] * 10, [False] * 10)["p_value"] < 0.01


def test_repetition_detector_negative():
    assert not has_repetition_loop(" ".join(str(i) for i in range(200)))


def test_huge_number_is_invalid_not_crash():
    r = score_item(S, "#### " + "1" * 400, 512, 512, False)
    assert not r["correct"] and r["step_verdict"] in ("unsupported_format", "wrong_digit")
    assert score_item(G, "The answer is " + "9" * 500, 10, 512, True)["correct"] is False


def test_fuzz_scorer_never_crashes():
    import random

    rng = random.Random(0)
    alphabet = "0123456789 ,.$#-+=eE\nabc Column:carry write The answer is ####"
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
        if rng.random() < 0.2:
            text += "#### " + "9" * rng.randint(1, 600)
        for item in (G, S):
            score_item(item, text, rng.randint(0, 600), 512, rng.random() < 0.5)
