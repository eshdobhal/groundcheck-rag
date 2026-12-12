from groundcheck.generation import build_prompt, parse_answer


def test_parses_verdict_and_citations():
    out = parse_answer("Aspirin lowers risk [1]. It also helps in some cases [2, 3].\nVerdict: Yes")
    assert out["verdict"] == "yes" and out["verdict_found"]
    assert out["citations"] == [1, 2, 3]
    assert "Verdict" not in out["answer"]


def test_markdown_bold_verdict():
    assert parse_answer("No effect [1].\n**Verdict: NO**")["verdict"] == "no"


def test_missing_verdict_defaults_to_maybe_and_is_flagged():
    out = parse_answer("It is unclear [1].")
    assert out["verdict"] == "maybe" and not out["verdict_found"]


def test_prompt_numbers_passages_from_one():
    p = build_prompt("Q?", [{"text": "alpha"}, {"text": "beta"}])
    assert "[1] alpha" in p and "[2] beta" in p and p.startswith("Question: Q?")
