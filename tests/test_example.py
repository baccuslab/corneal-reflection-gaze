"""The tutorial notebook must run, and the shipped example must give sensible gaze."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_tutorial_runs(tmp_path, monkeypatch):
    matplotlib.use("agg")
    shutil.copytree(EXAMPLES / "artificial_eye", tmp_path / "artificial_eye")
    monkeypatch.chdir(tmp_path)
    names = {}
    notebook = json.loads((EXAMPLES / "tutorial.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), names)
    assert (tmp_path / "artificial_eye_gaze.h5").exists()
    result, encoder = names["result"], names["encoder"]
    assert result.leds == ["se", "sw"]
    valid = np.isfinite(result.world["mean"][:, 1])
    assert np.corrcoef(result.world["mean"][valid, 1], encoder[valid])[0, 1] > 0.99
