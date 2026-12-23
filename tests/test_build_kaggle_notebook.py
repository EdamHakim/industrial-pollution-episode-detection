import json
from pathlib import Path

import pytest

from build_kaggle_notebook import build

SRC = Path(__file__).parents[1] / "notebooks/02_training.ipynb"


def text(nb):
    return ["".join(c["source"]) for c in nb["cells"]]


def test_kaggle_notebook_drops_local_cells_and_fixes_parameters(tmp_path):
    out = build(SRC, tmp_path / "k.ipynb")
    nb = json.loads(out.read_text(encoding="utf-8"))
    cells = text(nb)
    assert cells[0].startswith("# 02 · Training and evaluation") and sum(s.startswith("# 02") for s in cells) == 1   # one title
    assert not any(s.startswith(("if RUN_BASELINE:", "### 2.2", "### 2.3", "if SMOKE:\n    tmp")) for s in cells)
    assert not any("session routine" in s for s in cells)                            # the routine is not in the Kaggle notebook
    params = next(s for s in cells if "DEFAULT_CFG = dict(" in s)
    assert params.startswith('RUN_PHASE = "all"') and params.count("RUN_PHASE = ") == 1
    assert "SMOKE = False" in params and "SMOKE = True" not in "".join(cells)
    assert any(s.startswith("def hourly_score") or "def baseline_scores" in s for s in cells)  # section 8 needs the baseline
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code")
    # the cells kept are the source's cells in the same order
    src = text(json.loads(SRC.read_text(encoding="utf-8")))
    kept = [s for s in cells if not s.startswith('RUN_PHASE = "all"')]
    assert all(s in src for s in kept if not s.startswith("## 7."))


def test_build_refuses_when_an_expected_cell_is_missing(tmp_path):
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    nb["cells"] = [c for c in nb["cells"] if not "".join(c["source"]).startswith("### 2.3")]
    broken = tmp_path / "broken.ipynb"
    broken.write_text(json.dumps(nb), encoding="utf-8")
    with pytest.raises(AssertionError, match="2.3"):
        build(broken, tmp_path / "k.ipynb")


def test_kaggle_notebook_is_up_to_date_with_02(tmp_path):
    # fails after an edit of 02 until `uv run python scripts/build_kaggle_notebook.py` is rerun
    fresh = build(SRC, tmp_path / "k.ipynb").read_text(encoding="utf-8")
    assert (SRC.parent / "02_training_kaggle.ipynb").read_text(encoding="utf-8") == fresh, "rerun scripts/build_kaggle_notebook.py"


def test_kaggle_notebook_drops_section_9(tmp_path):
    # section 9 (local error analysis) is cut from its heading to the end
    nb = json.loads(build(SRC, tmp_path / "k.ipynb").read_text(encoding="utf-8"))
    cells = text(nb)
    assert not any(s.startswith("## 9.") or "if ANALYSIS:" in s for s in cells)
    src = text(json.loads(SRC.read_text(encoding="utf-8")))
    assert src[-1] != cells[-1] and src[[s.startswith("## 9.") for s in src].index(True) - 1] == cells[-1]


def test_build_refuses_without_one_section_9_heading(tmp_path):
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    nb["cells"] = [c for c in nb["cells"] if not "".join(c["source"]).startswith("## 9.")]
    broken = tmp_path / "broken.ipynb"
    broken.write_text(json.dumps(nb), encoding="utf-8")
    with pytest.raises(AssertionError, match="## 9."):
        build(broken, tmp_path / "k.ipynb")
