import pytest

from scripts.run_experiments import parse_configs

RET = ("bm25", "dense", "hybrid")
MODELS = ["phi4-mini", "qwen2.5:1.5b"]


def test_full_grid_is_model_major():
    grid = parse_configs(None, RET, MODELS)
    assert len(grid) == 6 and [m for _, m in grid[:3]] == ["phi4-mini"] * 3


def test_model_tag_with_colon_parses():
    assert parse_configs("dense/qwen2.5:1.5b, bm25/phi4-mini", RET, MODELS) == [("dense", "qwen2.5:1.5b"), ("bm25", "phi4-mini")]


def test_unknown_config_rejected():
    with pytest.raises(ValueError):
        parse_configs("dense/nope", RET, MODELS)
