"""Assemble the Lab 2 submission folder: executed notebook + report + source and result artefacts.

Mirrors the Lab 1 layout (``submissions/ID2223_Lab1_Huang_Li_Chen``). Run from the repo root:

    python lab2/scripts/package_submission.py
"""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "submissions/ID2223_Lab2_Huang_Li_Chen"

NOTEBOOK = ROOT / "lab2/notebooks/lab2_submission.ipynb"
REPORT_PDF = ROOT / "lab2/docs/lab2_report.pdf"
REPORT_TEX = ROOT / "lab2/docs/lab2_report.tex"
SOURCE_DIRS = ("configs", "docs", "results", "src", "tests", "scripts")

README = """# ID2223 Lab 2 submission

Deliverables required by the assignment:

1. `lab2_submission.ipynb` is the completed notebook with all outputs. It was executed top to
   bottom in one Google Colab session on a Tesla T4 (37 code cells, no error outputs) and is
   runnable from the first cell to the last on a Colab T4.
2. `lab2_report.pdf` is the 5-page report answering the assignment's report questions. Its
   LaTeX source is `lab2_report.tex`; rebuild it with `python lab2/scripts/build_report_pdf.py`.

`lab2/` holds the code and artefacts behind those two files: `src/` and `tests/` (the
unit-tested implementation), `scripts/` (report build and artefact regeneration), `results/`
(the measured CSVs, JSON and figures the report cites), `configs/` (the frozen retrieval
configuration) and `docs/` (the experiment contract and the per-role notes).

The notebook installs its own dependencies in its second cell
(`pip install -q vllm chromadb sentence-transformers rank_bm25 datasets`), so there is no
separate requirements file.
"""


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)

    for source in (NOTEBOOK, REPORT_PDF, REPORT_TEX):
        copy_file(source, TARGET / source.name)
    for name in SOURCE_DIRS:
        source_dir = ROOT / "lab2" / name
        if source_dir.is_dir():
            shutil.copytree(source_dir, TARGET / "lab2" / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (TARGET / "README.md").write_text(README, encoding="utf-8")

    notebook = json.loads((TARGET / "lab2_submission.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    errors = [o for c in notebook["cells"] for o in c.get("outputs", [])
              if o.get("output_type") == "error"]
    unexecuted = [i for i, c in enumerate(code_cells) if c.get("execution_count") is None]
    print(f"notebook: {len(notebook['cells'])} cells, {len(code_cells)} code cells, "
          f"{sum(len(c.get('outputs', [])) for c in code_cells)} outputs, "
          f"{len(errors)} error outputs, {len(unexecuted)} unexecuted code cells")
    assert not errors, "submission notebook contains error outputs"
    assert not unexecuted, f"submission notebook has unexecuted code cells: {unexecuted}"

    try:
        from pypdf import PdfReader
    except ImportError:
        print("pypdf not installed; skipping the PDF page check")
    else:
        pages = len(PdfReader(TARGET / "lab2_report.pdf").pages)
        print(f"report: {pages} pages")
        assert 3 <= pages <= 5, f"report must be 3-5 pages, got {pages}"

    size = sum(p.stat().st_size for p in TARGET.rglob("*") if p.is_file())
    print(f"packaged {TARGET.relative_to(ROOT)} ({size / 1e6:.1f} MB)")

    archive = shutil.make_archive(str(TARGET), "zip", root_dir=TARGET.parent, base_dir=TARGET.name)
    print(f"archive {Path(archive).relative_to(ROOT)} ({Path(archive).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
