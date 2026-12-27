"""Convert notebook sources (jupytext-style percent format) into .ipynb files.

Usage:
    python tools/build_notebooks.py            # build all nb_src/*.py
    python tools/build_notebooks.py 01         # build nb_src/*01*.py

Cell markers:
    # %%            -> code cell
    # %% [markdown] -> markdown cell (lines are written as Python comments)
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "nb_src"


def convert(path: Path) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    lines = path.read_text(encoding="utf-8").splitlines()

    mode = None  # None | "code" | "md"
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf, mode
        if mode is None:
            buf = []
            return
        text = "\n".join(buf).strip("\n")
        if mode == "code":
            if text.strip():
                nb.cells.append(nbformat.v4.new_code_cell(text))
        else:
            md_lines = []
            for ln in buf:
                if ln.startswith("# "):
                    md_lines.append(ln[2:])
                elif ln.startswith("#"):
                    md_lines.append(ln[1:])
                else:
                    md_lines.append(ln)
            md = "\n".join(md_lines).strip("\n")
            if md.strip():
                nb.cells.append(nbformat.v4.new_markdown_cell(md))
        buf = []

    for line in lines:
        if line.startswith("# %%"):
            flush()
            mode = "md" if "[markdown]" in line else "code"
        else:
            if mode is None:
                mode = "code"
            buf.append(line)
    flush()

    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata.language_info = {"name": "python", "version": "3.12"}
    return nb


def main() -> None:
    filters = sys.argv[1:]
    srcs = sorted(SRC.glob("*.py"))
    if filters:
        srcs = [p for p in srcs if any(f in p.name for f in filters)]
    if not srcs:
        raise SystemExit(f"no sources matched {filters} in {SRC}")
    for src in srcs:
        out = ROOT / src.with_suffix(".ipynb").name
        nb = convert(src)
        nbformat.write(nb, out)
        print(f"built {out.name} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
