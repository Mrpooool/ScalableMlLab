"""Compile the Lab 2 LaTeX report into lab2/docs/lab2_report.pdf.

Mirrors lab1/scripts/build_paper_pdf.py: the report source of record is the
LaTeX file lab2/docs/lab2_report.tex, which is typeset with a TeX engine into
the PDF deliverable.  Run it from the repository root:

    python lab2/scripts/build_report_pdf.py
"""

import argparse
import glob
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "lab2/docs"
SOURCE = DOCS / "lab2_report.tex"
OUTPUT = DOCS / "lab2_report.pdf"
BUILD = ROOT / ".runtime/lab2_report"

# TeX engines are looked up on PATH first; the Nix store is the fallback used by
# this machine, where no distribution package provides pdflatex.
ENGINE_CANDIDATES = (
    "/nix/store/*texlive-combined-full*/bin/pdflatex",
    "/nix/store/*texlive*/bin/pdflatex",
)


def find_engine(explicit):
    """Return the command used to run the TeX engine."""
    if explicit:
        resolved = shutil.which(explicit)
        if resolved:
            return resolved
        if Path(explicit).is_file():
            return explicit
        raise SystemExit(f"TeX engine not found: {explicit}")
    found = shutil.which("pdflatex")
    if found:
        return found
    for pattern in ENGINE_CANDIDATES:
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]
    if shutil.which("tectonic"):
        return shutil.which("tectonic")
    raise SystemExit(
        "No TeX engine available. Install one with\n"
        "  curl -sL https://yihui.org/tinytex/TinyTeX-1.tar.gz | tar -xz -C ~\n"
        "  ~/bin/tlmgr install booktabs tabularx microtype enumitem fancyhdr float xcolor hyperref lmodern\n"
        "or pass an explicit engine with --engine."
    )


def run_engine(engine, source, build):
    """Typeset `source` into `build`, twice, so cross-references resolve."""
    name = Path(engine).name
    for _ in range(2):
        if name == "tectonic":
            command = [engine, "--keep-logs", "--outdir", str(build), str(source)]
        else:
            command = [
                engine, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
                "-output-directory", str(build), str(source),
            ]
        subprocess.run(command, cwd=str(source.parent), check=True)


def count_pages(pdf, log=None):
    """Number of pages in a PDF.

    Uses pdfinfo when it is installed, then the page count that the TeX engine
    wrote into its log (always available here), and finally a scan of the raw
    PDF, which only works for PDFs without compressed object streams.
    """
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        out = subprocess.run([pdfinfo, str(pdf)], capture_output=True, text=True, check=True)
        match = re.search(r"^Pages:\s+(\d+)", out.stdout, flags=re.M)
        if match:
            return int(match.group(1))
    if log is not None and log.is_file():
        match = re.search(r"\((\d+) pages?", log.read_text(encoding="utf-8", errors="replace"))
        if match:
            return int(match.group(1))
    data = pdf.read_bytes()
    return len(re.findall(rb"/Type\s*/Page[^s]", data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=None,
                        help="TeX engine to use (default: auto-detect pdflatex, then tectonic)")
    args = parser.parse_args()

    engine = find_engine(args.engine)
    if not SOURCE.is_file():
        raise SystemExit(f"Missing report source: {SOURCE}")

    BUILD.mkdir(parents=True, exist_ok=True)
    run_engine(engine, SOURCE, BUILD)

    produced = BUILD / "lab2_report.pdf"
    if not produced.is_file():
        raise SystemExit(f"TeX engine produced no PDF: {produced}")
    shutil.copyfile(produced, OUTPUT)

    pages = count_pages(OUTPUT, BUILD / (SOURCE.stem + ".log"))
    print(f"engine:  {engine}")
    print(f"source:  {SOURCE}")
    print(f"output:  {OUTPUT}")
    print(f"pages:   {pages}")


if __name__ == "__main__":
    main()
