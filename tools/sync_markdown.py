"""Sync markdown cells of executed notebooks with their nb_src sources.

Used when only markdown (discussion text) was edited after execution, so the
outputs of the code cells are preserved.

Usage:
    python tools/sync_markdown.py 02_char_cnn 04_hdfs_rnn
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_notebooks import convert  # noqa: E402


def main() -> None:
    names = sys.argv[1:]
    if not names:
        raise SystemExit("give notebook names, e.g. 02_char_cnn")
    for name in names:
        src = convert(ROOT / "nb_src" / f"{name}.py")
        path = ROOT / f"{name}.ipynb"
        nb = nbformat.read(path, as_version=4)
        assert len(nb.cells) == len(src.cells), (
            f"{name}: cell count differs ({len(nb.cells)} vs {len(src.cells)}) — "
            "source changed structurally; re-execute instead")
        n = 0
        for old, new in zip(nb.cells, src.cells):
            assert old.cell_type == new.cell_type, f"{name}: cell type differs"
            if old.cell_type == "markdown" and old.source != new.source:
                old.source = new.source
                n += 1
        nbformat.write(nb, path)
        print(f"{name}: synced {n} markdown cell(s)")


if __name__ == "__main__":
    main()
