from groundcheck.claims import extract_claims, split_claims, strip_citations
from groundcheck.metrics import binary_report


def test_splits_sentences_and_keeps_citations():
    out = split_claims("Aspirin reduces risk [1]. It may cause bleeding in some older patients [2].")
    assert out == ["Aspirin reduces risk [1].", "It may cause bleeding in some older patients [2]."]


def test_splits_and_joined_clauses_when_both_sides_are_long_enough():
    out = split_claims("Mortality fell by ten percent in group A, and the length of stay rose in group B [1].")
    assert len(out) == 2


def test_does_not_split_short_fragments_or_abbreviations():
    assert len(split_claims("Smith et al. found a clear benefit in treated patients.")) == 1
    assert len(split_claims("Rates were low, and stable.")) == 1


def test_does_not_split_noun_phrase_after_and():
    s = "Pay depends on location and experience, and the state in which they work."
    assert len(split_claims(s)) == 1


def test_extract_claims_drops_meta_and_trims_lead_in():
    answer = ("Based on the provided passages, aspirin lowers stroke risk [1]. "
              "However, the passage does not provide the exact dose. "
              "It is unable to answer the question with confidence.")
    assert extract_claims(answer) == ["Aspirin lowers stroke risk [1]."]


def test_extract_claims_keeps_ordinary_claims_with_provided():
    assert len(extract_claims("Care provided by nurses reduced readmission rates in older patients.")) == 1


def test_strip_citations():
    assert strip_citations("It works [1, 2].") == "It works."


def test_binary_report_and_confusion():
    r = binary_report([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert r["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert r["precision"] == round(2 / 3, 4) and r["recall"] == round(2 / 3, 4)


def test_binary_report_no_positives_predicted():
    assert binary_report([1, 0], [0, 0])["f1"] == 0.0


def test_sentence_windows():
    from groundcheck.checker import sentence_windows
    text = "passage 1: One is here now. Two is here now. Three is here now. Four is here now."
    w = sentence_windows(text)
    assert w == ["One is here now. Two is here now. Three is here now.", "Two is here now. Three is here now. Four is here now."]
    assert sentence_windows("Short text.") == ["Short text."]  # fewer than 3 sentences -> one window


def test_macro_f1():
    from groundcheck.metrics import macro_f1
    assert macro_f1(["yes", "no", "maybe"], ["yes", "no", "maybe"]) == 1.0
    # always predicting 'yes' on 2 yes + 1 no: F1(yes)=0.8, others 0 -> macro 0.8/3
    assert abs(macro_f1(["yes", "yes", "no"], ["yes", "yes", "yes"]) - 0.8 / 3) < 1e-9
