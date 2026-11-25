"""The dashboard opens on the main full-size runs."""

from ui.runs import MAIN, preferred


def test_preferred_picks_the_main_arm_c_run_first():
    runs = ["ci-canary-claude-haiku-5-5", MAIN[2], MAIN[0], "day12-canary"]
    assert preferred(runs) == MAIN[0]
    assert preferred(["day12-canary", MAIN[2]]) == MAIN[2]
    assert preferred(["day12-canary"]) is None
    assert preferred(runs, MAIN[::-1]) == MAIN[2]
