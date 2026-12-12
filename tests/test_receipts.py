"""A tie or a different sampling stream must fail the paired test."""

import pytest

from studies.verify import compare, index


def test_duplicate_and_mismatched_rows():
    with pytest.raises(ValueError, match="duplicate"):
        index([{"seed": 17}] * 2, ["seed"], 2)
    a = {"targets": 128, "starts": "1" * 64, "test_bpb": 2.5}
    b = dict(a, fmt="small2", test_bpb=2.7, gptq_bpb=2.6)
    compare(a, b, 128, "test")
    for change in (
        {"targets": 127},
        {"starts": "2" * 64},
        {"test_bpb": float("nan")},
        {"gptq_bpb": a["test_bpb"]},
        {"test_bpb": 2.4},
    ):
        with pytest.raises(ValueError):
            compare(a, b | change, 128, "test")
