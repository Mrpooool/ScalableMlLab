# ID2223 Lab 2 submission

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
