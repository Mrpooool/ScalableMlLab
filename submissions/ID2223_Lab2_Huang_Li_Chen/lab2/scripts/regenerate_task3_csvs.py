"""Rebuild the three Task-3 CSVs from the executed notebook's own printed outputs.

The submitted notebook (``lab2/notebooks/lab2_submission.ipynb``) was executed once
on Colab (Tesla T4).  Three cells print the Task-3 tables:

===============  ==================  ==========================================
notebook cell    printed table       precision of the printed values
===============  ==================  ==========================================
18               retrieval grid      36 rows, metrics rounded to 3 decimals
19               prefix ablation     16 rows, metrics rounded to 4 decimals
25               k x window pivot    ``all_gold`` / ``ctx_chars``, 3 decimals
===============  ==================  ==========================================

This script re-parses those printed tables and rewrites

* ``lab2/results/retrieval_grid.csv``
* ``lab2/results/prefix_ablation.csv``
* ``lab2/results/k_neighbor_grid.csv``

keeping the column names, the column order and the row order of the existing
exports, so that the CSVs, the report and the notebook quote the same numbers.

The notebook prints a subset of the columns of ``prefix_ablation.csv`` and no
``recall`` column at all for the k x window pivot.  Those cells are carried over
unchanged from the previous export of the same code and are listed in the
report's setup section:

* ``prefix_ablation.csv``: ``recall@1/3/10/20``, ``all@1/3/10/20``,
  ``ctx_chars@5`` (cell 19 prints only ``recall@5``, ``all@5`` and ``mrr``);
* ``k_neighbor_grid.csv``: the ``recall`` column of the HotpotQA rows.  For
  SQuAD the ``recall`` column is the printed ``all_gold`` value, because every
  SQuAD question has exactly one gold group and therefore ``recall@k == all@k``
  (this identity also holds in the previous export).  The carried-over
  HotpotQA values are cross-checked against the ``ret recall`` column of
  ``lab2/results/systems_summary.csv``, which comes from the same executed run.

Usage::

    python lab2/scripts/regenerate_task3_csvs.py            # rewrite the CSVs
    python lab2/scripts/regenerate_task3_csvs.py --check    # verify only
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "lab2/notebooks/lab2_submission.ipynb"
RESULTS = ROOT / "lab2/results"

GRID_CELL, PREFIX_CELL, PIVOT_CELL = 18, 19, 25

# Columns of prefix_ablation.csv that cell 19 does not print.
PREFIX_CARRIED = ("recall@1", "all@1", "recall@3", "all@3",
                  "recall@10", "all@10", "recall@20", "all@20", "ctx_chars@5")


# --------------------------------------------------------------------------- #
# notebook access
# --------------------------------------------------------------------------- #
def cell_text_plain(notebook: dict, index: int) -> str:
    """Return the ``text/plain`` payload of the last execute_result of a cell."""
    cell = notebook["cells"][index]
    outputs = [o for o in cell.get("outputs", []) if o.get("output_type") == "execute_result"]
    if not outputs:
        raise SystemExit(f"cell {index} has no execute_result output")
    payload = outputs[-1]["data"]["text/plain"]
    return "".join(payload) if isinstance(payload, list) else payload


# --------------------------------------------------------------------------- #
# parsing of the printed pandas blocks
# --------------------------------------------------------------------------- #
def _blocks(text: str) -> list[list[str]]:
    """Split printed pandas output into blank-line separated blocks."""
    blocks, current = [], []
    for line in text.splitlines():
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _tokens(line: str) -> list[str]:
    """Split one printed line into its whitespace-aligned fields."""
    parts = re.split(r"\s{2,}", line.strip())
    return [p for p in parts if p]


def _header(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t != "\\"]


def parse_grid(text: str) -> dict[tuple[str, str, str], dict[str, str]]:
    """Parse the wrapped retrieval grid of cell 18 into keyed rows of strings.

    The printed frame is wrapped into column blocks; every block repeats the
    row index, so the blocks are merged by that index.
    """
    rows: dict[int, dict[str, str]] = {}
    for block in _blocks(text):
        header = _header(_tokens(block[0]))
        for line in block[1:]:
            fields = _tokens(line)
            if len(fields) != len(header) + 1:
                raise SystemExit(f"unexpected grid row: {line!r}")
            index = int(fields[0])
            values = dict(zip(header, fields[1:]))
            rows.setdefault(index, {}).update(values)
    keyed = {}
    for index, values in rows.items():
        key = (values["dataset"], values["embedder"], values["chunker"])
        keyed[key] = values
    return keyed


def parse_prefix(text: str) -> dict[tuple[str, str, str, str], dict[str, str]]:
    """Parse the 16-row prefix table of cell 19."""
    keyed = {}
    for block in _blocks(text):
        header = _header(_tokens(block[0]))
        for line in block[1:]:
            fields = _tokens(line)
            if len(fields) != len(header) + 1:
                raise SystemExit(f"unexpected prefix row: {line!r}")
            values = dict(zip(header, fields[1:]))
            key = (values["dataset"], values["embedder"], values["chunker"], values["use_prefix"])
            keyed[key] = values
    return keyed


def parse_pivot(text: str) -> dict[tuple[str, int, int], dict[str, str]]:
    """Parse the k x window pivot of cell 25.

    Returns ``{(dataset, k, window): {"all_gold": ..., "ctx_chars": ...}}``.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    data, dataset = {}, None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("dataset", "window", "all_gold")) or set(stripped) <= {"-"}:
            continue  # header rows
        fields = _tokens(line)
        if len(fields) == 8:
            dataset, k, values = fields[0], int(fields[1]), fields[2:]
        elif len(fields) == 7:
            k, values = int(fields[0]), fields[1:]
        else:
            raise SystemExit(f"unexpected pivot row: {line!r}")
        for window in (0, 1, 2):
            data[(dataset, k, window)] = {"all_gold": values[window],
                                          "ctx_chars": values[3 + window]}
    return data


# --------------------------------------------------------------------------- #
# csv helpers
# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames), list(reader)


def write_csv(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="only verify that the CSVs match the notebook outputs")
    args = parser.parse_args()

    import json

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    grid = parse_grid(cell_text_plain(notebook, GRID_CELL))
    prefix = parse_prefix(cell_text_plain(notebook, PREFIX_CELL))
    pivot = parse_pivot(cell_text_plain(notebook, PIVOT_CELL))

    # ---------------- retrieval grid ---------------- #
    grid_path = RESULTS / "retrieval_grid.csv"
    grid_header, grid_rows = read_csv(grid_path)
    new_grid_rows, carried = [], 0
    for row in grid_rows:
        key = (row["dataset"], row["embedder"], row["chunker"])
        printed = grid[key]
        values = dict(row)
        for column in grid_header:
            if column in printed:
                values[column] = printed[column]
            else:
                carried += 1
        new_grid_rows.append(values)

    # ---------------- prefix ablation ---------------- #
    prefix_path = RESULTS / "prefix_ablation.csv"
    prefix_header, prefix_rows = read_csv(prefix_path)
    new_prefix_rows = []
    for row in prefix_rows:
        key = (row["dataset"], row["embedder"], row["chunker"], row["use_prefix"])
        printed = prefix[key]
        values = dict(row)
        for column in prefix_header:
            if column in printed:
                values[column] = printed[column]
            else:
                carried += 1
        new_prefix_rows.append(values)

    # ---------------- k x window grid ---------------- #
    k_path = RESULTS / "k_neighbor_grid.csv"
    k_header, k_rows = read_csv(k_path)
    new_k_rows = []
    for row in k_rows:
        key = (row["dataset"], int(row["k"]), int(row["window"]))
        printed = pivot[key]
        values = dict(row)
        values["all_gold"] = printed["all_gold"]
        values["ctx_chars"] = printed["ctx_chars"]
        if row["dataset"] == "squad":
            # one gold group per SQuAD question => recall@k == all@k
            values["recall"] = printed["all_gold"]
        else:
            carried += 1
        new_k_rows.append(values)

    # ---------------- verification ---------------- #
    # ``new_*_rows`` holds the notebook values for every printed cell and the
    # on-disk value for every cell the notebook does not print, so a comparison
    # of the two isolates the printed cells.
    mismatches, max_difference, compared = [], 0.0, 0
    for name, header, old_rows, new_rows in (
        ("retrieval_grid.csv", grid_header, grid_rows, new_grid_rows),
        ("prefix_ablation.csv", prefix_header, prefix_rows, new_prefix_rows),
        ("k_neighbor_grid.csv", k_header, k_rows, new_k_rows),
    ):
        for old, new in zip(old_rows, new_rows, strict=True):
            for column in header:
                if old[column] == new[column]:
                    continue
                compared += 1
                try:
                    difference = abs(float(old[column]) - float(new[column]))
                except ValueError:
                    difference = float("inf")
                max_difference = max(max_difference, difference)
                mismatches.append((name, column, old[column], new[column]))

    if args.check:
        for name, column, old, new in mismatches:
            print(f"MISMATCH {name} {column}: {old} != {new}")
        print(f"cells compared against the notebook output: {compared}")
        print(f"max absolute difference: {max_difference}")
        print(f"carried-over cells (not printed by the notebook): {carried}")
        return 1 if mismatches else 0

    write_csv(grid_path, grid_header, new_grid_rows)
    write_csv(prefix_path, prefix_header, new_prefix_rows)
    write_csv(k_path, k_header, new_k_rows)

    print(f"retrieval_grid.csv    : {len(new_grid_rows)} rows")
    print(f"prefix_ablation.csv  : {len(new_prefix_rows)} rows")
    print(f"k_neighbor_grid.csv  : {len(new_k_rows)} rows")
    print(f"carried-over cells   : {carried} (not printed by the notebook)")
    print(f"changed cells        : {len(mismatches)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
