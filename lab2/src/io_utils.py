"""Reproducible I/O utilities and environment metadata capture for Lab 2."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence


def get_git_commit() -> str:
    """Return short git commit SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def collect_environment_info(llm_backend: str = "none") -> dict[str, Any]:
    """Capture hardware, runtime, and library versions for fair reporting."""
    info: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": get_git_commit(),
        "platform": "colab" if os.path.isdir("/content") else platform.system().lower(),
        "python_version": platform.python_version(),
        "device_name": "cpu",
        "cuda_available": False,
        "llm_backend": llm_backend,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except ImportError:
        info["torch_version"] = None

    for pkg in ("chromadb", "sentence_transformers", "vllm", "datasets", "rank_bm25"):
        try:
            mod = __import__(pkg)
            info[f"{pkg}_version"] = getattr(mod, "__version__", "installed")
        except ImportError:
            info[f"{pkg}_version"] = None
    return info


def write_json(path: str | Path, payload: Any) -> Path:
    """Atomically write JSON with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def write_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Atomically write list of dict rows to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for k in row.keys():
                if k not in keys:
                    keys.append(k)
        fieldnames = keys

    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(target)
    return target


def save_chosen_retrieval(
    path: str | Path,
    chosen: Mapping[str, Mapping[str, Any]],
    notes: str = "",
) -> Path:
    """Save Role A's frozen retrieval configuration for Roles B and C."""
    payload = {
        "schema_version": "1.0",
        "chosen": {ds: dict(cfg) for ds, cfg in chosen.items()},
        "notes": notes,
        "environment": collect_environment_info(llm_backend="none"),
    }
    return write_json(path, payload)
