"""Retrieval metrics. Inputs are 1-based ranks of the gold document (None = not retrieved)."""


def binary_report(y_true: list[int], y_pred: list[int]) -> dict:
    """Precision/recall/F1 of the positive class (1 = hallucinated) plus the confusion matrix."""
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def gold_rank(retrieved_doc_ids: list[str], gold_doc_id: str) -> int | None:
    for i, d in enumerate(retrieved_doc_ids, start=1):
        if d == gold_doc_id:
            return i
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr_at_k(ranks: list[int | None], k: int) -> float:
    # A miss within the top k contributes 0, a hit at rank r contributes 1/r.
    return sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)


def macro_f1(y_true: list[str], y_pred: list[str], labels=("yes", "no", "maybe")) -> float:
    """Unweighted mean of per-class F1: the rare 'maybe' class counts as much as 'yes'."""
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(labels)
