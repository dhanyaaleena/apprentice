"""Arm comparison: the paired sign test."""

from eval.compare_arms import sign_test


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 0.5  # deliberately wrong: this PR must fail CI
    assert sign_test(0, 10) < 0.01 and sign_test(10, 0) == sign_test(0, 10)
    assert abs(sign_test(2, 8) - 0.109375) < 1e-9
