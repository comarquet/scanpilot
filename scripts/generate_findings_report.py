#!/usr/bin/env python3
"""
generate_findings_report.py

Generates an HTML report from findings_validation.json.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

INPUT = Path("data/findings_validation.json")
OUTPUT = Path("results/findings_validation.html")

STATUS_LABEL = {
    "validated": ("OK", "#1e8449", "#d5f5e3"),
    "uncertain": ("UNCERTAIN", "#922b21", "#fadbd8"),
    "image_mismatch": ("IMAGE MISMATCH", "#784212", "#fdebd0"),
    "to_check": ("TO CHECK", "#1a5276", "#d6eaf8"),
    "no_pulmonary_findings": ("NO PULMONARY FINDINGS", "#6d6d6d", "#f2f3f4"),
}

FLAG_BADGE = {
    "OK": ('<span style="background:#1e8449;color:#fff;padding:2px 8px;border-radius:10px;font-size:0.8em">✓ OK</span>'),
    "UNCERTAIN": ('<span style="background:#922b21;color:#fff;padding:2px 8px;border-radius:10px;font-size:0.8em">⚠ UNCERTAIN</span>'),
    "IMAGE_MISMATCH": ('<span style="background:#784212;color:#fff;padding:2px 8px;border-radius:10px;font-size:0.8em">⚡ IMAGE MISMATCH</span>'),
    "TO_CHECK": ('<span style="background:#1a5276;color:#fff;padding:2px 8px;border-radius:10px;font-size:0.8em">? TO CHECK</span>'),
}


def seg_coverage_html(coverage: dict | None) -> str:
    if coverage is None:
        return '<span style="color:#922b21"><em>No SEG file for this exam</em></span>'
    if not coverage:
        return "<em>No active segment</em>"
    rows = []
    for fn, imgs in sorted(coverage.items()):
        imgs_str = ", ".join(str(i) for i in imgs) if imgs else "—"
        rows.append(f"<tr><td>Finding.{fn}</td><td>{imgs_str}</td></tr>")
    return (
        '<table style="width:auto;margin:4px 0">'
        "<tr><th>Segment</th><th>Covered images</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def findings_table_html(findings: list[dict]) -> str:
    if not findings:
        return ""
    rows = []
    for f in findings:
        fn = f"F{f['finding_number']}" if f["finding_number"] is not None else "(no tag)"
        img = f"Image&nbsp;{f['image_number']}" if f["image_number"] else "—"
        flag = FLAG_BADGE.get(f.get("flag", ""), "")
        reason = f.get("reason", "")
        reason_html = f'<br><small style="color:#777">{reason}</small>' if reason else ""
        rows.append(
            f"<tr><td>{flag}</td><td><strong>{fn}</strong></td>"
            f"<td>{img}</td><td>{f['description']}{reason_html}</td></tr>"
        )
    return (
        '<table style="margin:8px 0">'
        "<tr><th>Flag</th><th>Finding</th><th>Image</th><th>Description</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def render_entry(entry: dict) -> str:
    pid = entry["patient_id"]
    acc = entry["accession_number"]
    status = entry["status"]
    label, color, bg = STATUS_LABEL.get(status, (status, "#333", "#fff"))

    badge = (
        f'<span style="background:{color};color:#fff;padding:3px 12px;'
        f'border-radius:12px;font-size:0.85em;font-weight:bold">{label}</span>'
    )

    all_findings = (
        entry.get("ok_findings", [])
        + entry.get("uncertain_findings", [])
        + entry.get("image_mismatch_findings", [])
        + entry.get("to_check_findings", [])
    )

    html = f"""
<div style="border:1px solid #ddd;border-radius:8px;padding:16px 20px;margin:16px 0;background:{bg}">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:10px">
    <h2 style="margin:0;color:#1a5276">Patient&nbsp;<code>{pid}</code></h2>
    <span style="color:#555">AccNum&nbsp;<code>{acc}</code></span>
    {badge}
  </div>
  <div style="margin-bottom:8px">
    <strong>SEG coverage&nbsp;(algo):</strong><br>
    {seg_coverage_html(entry.get("seg_coverage"))}
  </div>
  <div>
    <strong>Lesions extracted from report:</strong><br>
    {findings_table_html(all_findings) if all_findings else "<em style='color:#777'>No pulmonary lesion identified in the report.</em>"}
  </div>
</div>
"""
    return html


def main() -> None:
    data = json.loads(INPUT.read_text())

    counts = {
        "uncertain": sum(1 for r in data if r["uncertain_findings"]),
        "image_mismatch": sum(1 for r in data if r["image_mismatch_findings"] and not r["uncertain_findings"]),
        "to_check": sum(1 for r in data if r["to_check_findings"] and not r["uncertain_findings"] and not r["image_mismatch_findings"]),
        "ok": sum(1 for r in data if r["status"] == "validated"),
        "no_findings": sum(1 for r in data if r["status"] == "no_pulmonary_findings"),
    }

    summary_html = f"""
<div style="display:flex;gap:16px;flex-wrap:wrap;margin:16px 0">
  <div style="background:#d5f5e3;border-radius:8px;padding:12px 20px;text-align:center">
    <div style="font-size:2em;font-weight:bold;color:#1e8449">{counts['ok']}</div>
    <div style="color:#555;font-size:0.9em">OK</div>
  </div>
  <div style="background:#fadbd8;border-radius:8px;padding:12px 20px;text-align:center">
    <div style="font-size:2em;font-weight:bold;color:#922b21">{counts['uncertain']}</div>
    <div style="color:#555;font-size:0.9em">UNCERTAIN</div>
  </div>
  <div style="background:#fdebd0;border-radius:8px;padding:12px 20px;text-align:center">
    <div style="font-size:2em;font-weight:bold;color:#784212">{counts['image_mismatch']}</div>
    <div style="color:#555;font-size:0.9em">IMAGE MISMATCH</div>
  </div>
  <div style="background:#d6eaf8;border-radius:8px;padding:12px 20px;text-align:center">
    <div style="font-size:2em;font-weight:bold;color:#1a5276">{counts['to_check']}</div>
    <div style="color:#555;font-size:0.9em">TO CHECK</div>
  </div>
  <div style="background:#f2f3f4;border-radius:8px;padding:12px 20px;text-align:center">
    <div style="font-size:2em;font-weight:bold;color:#6d6d6d">{counts['no_findings']}</div>
    <div style="color:#555;font-size:0.9em">EMPTY REPORT</div>
  </div>
</div>
"""

    entries_html = "\n".join(render_entry(e) for e in data)

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Findings validation — reports vs algorithm</title>
  <style>
    body {{ font-family: -apple-system, sans-serif; max-width: 960px; margin: 40px auto; padding: 0 20px; color: #222; }}
    h1 {{ border-bottom: 2px solid #333; padding-bottom: 8px; }}
    h2 {{ margin: 0; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; font-size: 0.9em; }}
    th {{ background: #f0f4f8; font-weight: bold; }}
    code {{ background: #f0f0f0; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }}
  </style>
</head>
<body>
<h1>Findings validation — clinical reports vs segmentation algorithm</h1>
<strong>Generated:</strong> {now} &nbsp;|&nbsp;
<strong>Exams analyzed:</strong> {len(data)}<br><br>

<h2 style="border-bottom:1px solid #ddd;padding-bottom:6px">Summary</h2>
{summary_html}

<h2 style="border-bottom:1px solid #ddd;padding-bottom:6px;margin-top:24px">Detail per exam</h2>
{entries_html}

<hr>
<p style="color:#999;font-size:0.8em">
  <strong>Legend:</strong>
  ✓ OK = finding (FX) present in report AND in SEG with covered image ·
  ⚠ UNCERTAIN = finding (FX) in report but absent from SEG (or no SEG for this exam) ·
  ⚡ IMAGE MISMATCH = SEG segment exists but does not cover the image cited in the report ·
  ? TO CHECK = pulmonary lesion mentioned without (FX) tag, no cross-reference possible
</p>
</body>
</html>
"""

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Report saved → {OUTPUT}")


if __name__ == "__main__":
    main()
