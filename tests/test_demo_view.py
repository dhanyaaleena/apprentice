import json
from pathlib import Path

import numpy as np

from small_model.baseline import LinearModel
from ui.demo_view import demo_model


def _run(root: Path, run: str, *, finished: bool = True) -> None:
    folder = root / "runs" / run / "small_models"
    LinearModel(["a", "b"], np.eye(2, 3, dtype=np.float32), np.zeros(2, np.float32), "m").save(
        folder / "baseline-week3.npz"
    )
    (folder / "LIVE").write_text("baseline-week3")
    routers = root / "runs" / run / "routers"
    routers.mkdir(parents=True)
    (routers / "baseline-week3.json").write_text(
        json.dumps({"temperature": 0.7, "threshold": 0.6, "calib": {"reference": "haiku+memory"}})
    )
    if finished:
        (root / "runs" / run / "weeks.json").write_text("{}")


def test_demo_model_reads_the_live_model_and_router(tmp_path: Path):
    _run(tmp_path, "r1")
    d = demo_model(tmp_path, "r1")
    assert d["ready"] and d["model"] == "baseline-week3" and d["week"] == 3
    assert d["classes"] == ["a", "b"] and len(d["weights"]) == 2 and len(d["weights"][0]) == 3
    assert (d["temperature"], d["threshold"], d["reference"]) == (0.7, 0.6, "haiku+memory")


def test_demo_model_skips_unfinished_preferred_runs(tmp_path: Path):
    from ui.demo_view import PREFERRED

    _run(tmp_path, PREFERRED[0], finished=False)
    assert demo_model(tmp_path) == {"ready": False}
    _run(tmp_path, PREFERRED[1])
    assert demo_model(tmp_path)["run_id"] == PREFERRED[1]
