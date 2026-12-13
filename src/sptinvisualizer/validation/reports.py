"""JSON and Markdown report writers for SPTinVisualizer v8 (Revision 3.1).

Generates structured reports under `reports/`:
- input_report.json / .md
- ground_report.json / .md
- inference_report.json / .md
- point_preservation_report.json / .md
- execution_manifest.json / .md
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]


def _json_default(obj: Any) -> Any:
    """Serialize NumPy scalars, arrays, Paths, and datetimes safely for JSON."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)
    return path


def write_json_report(data: Mapping[str, Any], output_path: PathLike) -> Path:
    """Write a report dictionary to JSON atomically with timestamp metadata."""
    path = Path(output_path)
    payload = dict(data)
    payload.setdefault("generated_at_utc", dt.datetime.now(dt.timezone.utc).isoformat())
    serialized = json.dumps(payload, indent=2, sort_keys=False, default=_json_default) + "\n"
    return _atomic_write_text(path, serialized)


def _format_value_md(val: Any) -> str:
    if isinstance(val, float):
        return f"{val:.4f}"
    if isinstance(val, (dict, list)):
        return json.dumps(val, default=_json_default)
    return str(val)


def write_markdown_report(
    title: str,
    sections: Sequence[Tuple[str, Any]],
    output_path: PathLike,
) -> Path:
    """Write a clean Markdown report from `(heading, body)` sections.

    `body` may be a string, a mapping (rendered as a 2-column table), or a
    sequence of dicts (rendered as a multi-column Markdown table).
    """
    path = Path(output_path)
    lines: list[str] = [
        f"# {title}",
        "",
        f"Generated (UTC): `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
        "",
    ]

    for heading, body in sections:
        lines.append(f"## {heading}")
        lines.append("")
        if isinstance(body, str):
            lines.append(body.strip())
        elif isinstance(body, Mapping):
            lines.append("| Key | Value |")
            lines.append("|---|---|")
            for k, v in body.items():
                lines.append(f"| {k} | {_format_value_md(v)} |")
        elif isinstance(body, Sequence) and len(body) > 0 and isinstance(body[0], Mapping):
            cols = list(body[0].keys())
            lines.append("| " + " | ".join(str(c) for c in cols) + " |")
            lines.append("|" + "|".join("---" for _ in cols) + "|")
            for row in body:
                lines.append("| " + " | ".join(_format_value_md(row.get(c, "")) for c in cols) + " |")
        else:
            lines.append(_format_value_md(body))
        lines.append("")

    return _atomic_write_text(path, "\n".join(lines).rstrip() + "\n")


def _write_paired_report(
    name: str,
    title: str,
    data: Mapping[str, Any],
    reports_dir: PathLike,
    write_markdown: bool = True,
) -> dict[str, Path]:
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_json_report(data, out_dir / f"{name}.json")
    paths = {"json": json_path}
    if write_markdown:
        sections: list[Tuple[str, Any]] = []
        scalar_items: dict[str, Any] = {}
        for k, v in data.items():
            if isinstance(v, Mapping):
                sections.append((str(k), v))
            elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], Mapping):
                sections.append((str(k), v))
            else:
                scalar_items[str(k)] = v
        if scalar_items:
            sections.insert(0, ("Summary", scalar_items))
        md_path = write_markdown_report(title, sections, out_dir / f"{name}.md")
        paths["markdown"] = md_path
    return paths


def write_input_report(
    input_info: Mapping[str, Any],
    reports_dir: PathLike,
    write_markdown: bool = True,
) -> dict[str, Path]:
    """Write `input_report.json` (and optional `input_report.md`)."""
    return _write_paired_report(
        "input_report", "Input LAS Inspection Report", input_info, reports_dir, write_markdown
    )


def write_ground_report(
    ground_info: Mapping[str, Any],
    reports_dir: PathLike,
    write_markdown: bool = True,
) -> dict[str, Path]:
    """Write `ground_report.json` (and optional `ground_report.md`)."""
    return _write_paired_report(
        "ground_report", "Ground, DTM & HAG Diagnostics Report", ground_info, reports_dir, write_markdown
    )


def write_inference_report(
    inference_info: Mapping[str, Any],
    reports_dir: PathLike,
    write_markdown: bool = True,
) -> dict[str, Path]:
    """Write `inference_report.json` (and optional `inference_report.md`)."""
    return _write_paired_report(
        "inference_report", "DALES SPT Inference Report", inference_info, reports_dir, write_markdown
    )


def write_point_preservation_report(
    preservation_info: Mapping[str, Any],
    reports_dir: PathLike,
    write_markdown: bool = True,
) -> dict[str, Path]:
    """Write `point_preservation_report.json` (and optional `point_preservation_report.md`)."""
    return _write_paired_report(
        "point_preservation_report",
        "Point Preservation & LAS Verification Report",
        preservation_info,
        reports_dir,
        write_markdown,
    )


def write_execution_manifest(
    manifest_info: Mapping[str, Any],
    reports_dir: PathLike,
    write_markdown: bool = True,
) -> dict[str, Path]:
    """Write `execution_manifest.json` (and optional `execution_manifest.md`)."""
    return _write_paired_report(
        "execution_manifest",
        "Pipeline Execution Manifest",
        manifest_info,
        reports_dir,
        write_markdown,
    )
