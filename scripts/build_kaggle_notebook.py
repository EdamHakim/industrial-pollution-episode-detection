"""Build notebooks/02_training_kaggle.ipynb from notebooks/02_training.ipynb: the Kaggle path only.

Drops the local-only cells (baseline grid, its checks and plots; the SMOKE training checks), fixes SMOKE = False,
puts RUN_PHASE on the first line of the parameters cell, removes the Kaggle session routine (it stays in 02), cuts section 9
(local error analysis) from its heading to the end, clears outputs.
Rerun after every edit of 02_training.ipynb:  uv run python scripts/build_kaggle_notebook.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
DROP = ["### 2.2", "if RUN_BASELINE:\n    GRID", "if RUN_BASELINE:\n    assert len(grid)", "### 2.3", "if RUN_BASELINE:\n    net",
        "if SMOKE:\n    tmp"]
SECTION_9 = "## 9."
ROUTINE, VALIDATION = "**Kaggle session routine:**", "\n\n**Validation"


def build(src=ROOT / "notebooks/02_training.ipynb", dst=ROOT / "notebooks/02_training_kaggle.ipynb"):
    nb = json.loads(Path(src).read_text(encoding="utf-8"))
    text = lambda c: "".join(c["source"])
    for p in DROP:   # a later edit of 02 must not silently leave a local cell in, or drop the wrong one
        assert sum(text(c).startswith(p) for c in nb["cells"]) == 1, f"expected one cell starting with {p!r}"
    cells = [c for c in nb["cells"] if not text(c).startswith(tuple(DROP))]
    k = [i for i, c in enumerate(cells) if text(c).startswith(SECTION_9)]
    assert len(k) == 1, f"expected one cell starting with {SECTION_9!r}"
    cells = cells[:k[0]]   # section 9 (error analysis) is local only

    params = [c for c in cells if "DEFAULT_CFG = dict(" in text(c)]
    assert len(params) == 1, "expected one parameters cell"
    s = text(params[0])
    phase = re.search(r'^RUN_PHASE = "(\w+)".*\n', s, re.M)
    assert phase and re.search(r"^SMOKE = .*$", s, re.M), "parameters cell must set RUN_PHASE and SMOKE"
    s = s.replace(phase.group(0), "")
    s = re.sub(r"^SMOKE = .*$", "SMOKE = False                    # always off in the Kaggle notebook", s, flags=re.M)
    s = f'RUN_PHASE = "{phase.group(1)}"   # all = fixes -> combine -> moment -> search -> final until the session ends; or one phase (section 7)\n\n' + s
    params[0]["source"] = s.splitlines(keepends=True)

    sec7 = [c for c in cells if text(c).startswith("## 7.")]
    assert len(sec7) == 1 and ROUTINE in text(sec7[0]) and VALIDATION in text(sec7[0]), "section 7 must hold the session routine"
    s = text(sec7[0])
    a, b = s.index(ROUTINE), s.index(VALIDATION)
    sec7[0]["source"] = (s[:a].rstrip() + s[b:]).splitlines(keepends=True)   # the session routine stays in 02 only

    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb["cells"] = cells
    for k, c in enumerate(nb["cells"]):
        c["id"] = f"k{k:02d}"
    Path(dst).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return Path(dst)


if __name__ == "__main__":
    print("written", build())
