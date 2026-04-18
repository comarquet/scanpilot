"""
Pipeline: Orthanc CT series -> dcm-seg-nodules -> Orthanc SEG upload + HTML report.

Optimization: instead of scanning all Orthanc series, we query Orthanc only for
the SeriesInstanceUIDs present in the bundled registry (at most 17 lightweight
requests instead of downloading 100+ series).

Usage:
    uv run orthanc-pipeline
    uv run orthanc-pipeline --output results/ --report report.html
"""

from __future__ import annotations

import argparse
import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
import requests

from dcm_seg_nodules import registry as seg_registry

from .lib.Constants import Constants

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Orthanc client (minimal, focused on what the pipeline needs)
# ---------------------------------------------------------------------------


class OrthancClient:
    def __init__(self) -> None:
        self.url = Constants.ORTHANC_URL.rstrip("/")
        self.auth = (Constants.ORTHANC_USERNAME, Constants.ORTHANC_PASSWORD)

    def get(self, path: str, **kwargs) -> requests.Response:
        r = requests.get(f"{self.url}{path}", auth=self.auth, **kwargs)
        r.raise_for_status()
        return r

    def post(self, path: str, **kwargs) -> requests.Response:
        r = requests.post(f"{self.url}{path}", auth=self.auth, **kwargs)
        r.raise_for_status()
        return r

    def find_series_by_uid(self, series_instance_uid: str) -> list[str]:
        """Return Orthanc internal series IDs matching a DICOM SeriesInstanceUID."""
        result = self.post(
            "/tools/find",
            json={
                "Level": "Series",
                "Query": {"SeriesInstanceUID": series_instance_uid},
            },
        )
        return result.json()

    def get_series_info(self, series_id: str) -> dict:
        return self.get(f"/series/{series_id}").json()

    def get_patient_info(self, patient_id: str) -> dict:
        return self.get(f"/patients/{patient_id}").json()

    def get_study_info(self, study_id: str) -> dict:
        return self.get(f"/studies/{study_id}").json()

    def download_instance(self, instance_id: str, dest: Path) -> Path:
        r = self.get(f"/instances/{instance_id}/file", stream=True)
        filepath = dest / f"{instance_id}.dcm"
        with open(filepath, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return filepath

    def upload_file(self, filepath: Path) -> dict:
        with open(filepath, "rb") as f:
            r = self.post(
                "/instances",
                data=f.read(),
                headers={"Content-Type": "application/dicom"},
            )
        return r.json()


# ---------------------------------------------------------------------------
# Nodule extraction from SEG pixel data
# ---------------------------------------------------------------------------


@dataclass
class Nodule:
    number: int
    diameter: str
    x: float
    y: float
    z: float
    z_min: float
    z_max: float


def extract_nodules(
    seg_path: Path, info_text: str | None
) -> tuple[list[Nodule], float]:
    """Parse a DICOM SEG file and return centroid + diameter for each nodule."""
    import re

    ds = pydicom.dcmread(str(seg_path))

    # Parse diameters from info text
    diameters: dict[int, str] = {}
    if info_text:
        for line in info_text.splitlines():
            line = line.strip()
            if line.startswith("- Finding"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    num = int(parts[0].replace("- Finding", "").strip())
                    diameters[num] = parts[1].strip()

    # Build seg_num → finding_number from DICOM SegmentSequence labels
    # (e.g. "Finding.3" → 3). Falls back to seg_num if no label found.
    seg_num_to_finding: dict[int, int] = {}
    if hasattr(ds, "SegmentSequence"):
        for seg in ds.SegmentSequence:
            desc = str(getattr(seg, "SegmentDescription", "") or getattr(seg, "SegmentLabel", ""))
            match = re.search(r"Finding[.\s_]?(\d+)", desc, re.IGNORECASE)
            seg_num_to_finding[int(seg.SegmentNumber)] = (
                int(match.group(1)) if match else int(seg.SegmentNumber)
            )

    if not hasattr(ds, "PerFrameFunctionalGroupsSequence"):
        return [], float("nan")

    frames = ds.PerFrameFunctionalGroupsSequence
    pixel_array = ds.pixel_array

    all_z_positions = [
        float(frame.PlanePositionSequence[0].ImagePositionPatient[2])
        for frame in frames
    ]
    z_ct_max = max(all_z_positions) if all_z_positions else float("nan")

    seg_data: dict[int, list[np.ndarray]] = {}
    seg_z: dict[int, list[float]] = {}

    for i, frame in enumerate(frames):
        seg_num = int(frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        finding_num = seg_num_to_finding.get(seg_num, seg_num)
        pos = [float(v) for v in frame.PlanePositionSequence[0].ImagePositionPatient]
        mask = pixel_array[i]

        if not mask.any():
            continue

        if hasattr(frame, "PlaneOrientationSequence"):
            orientation = [
                float(v)
                for v in frame.PlaneOrientationSequence[0].ImageOrientationPatient
            ]
            spacing = [float(v) for v in frame.PixelMeasuresSequence[0].PixelSpacing]
            row_dir = np.array(orientation[:3])
            col_dir = np.array(orientation[3:])
            origin = np.array(pos)
            ys, xs = np.where(mask)
            coords = [
                origin + x * spacing[1] * row_dir + y * spacing[0] * col_dir
                for x, y in zip(xs, ys)
            ]
            seg_data.setdefault(finding_num, []).extend(coords)

        seg_z.setdefault(finding_num, []).append(pos[2])

    nodules = []
    for finding_num in sorted(seg_data.keys()):
        arr = np.array(seg_data[finding_num])
        centroid = arr.mean(axis=0)
        z_vals = seg_z[finding_num]
        nodules.append(
            Nodule(
                number=finding_num,
                diameter=diameters.get(finding_num, "N/A"),
                x=round(float(centroid[0]), 1),
                y=round(float(centroid[1]), 1),
                z=round(float(centroid[2]), 1),
                z_min=round(min(z_vals), 1),
                z_max=round(max(z_vals), 1),
            )
        )
    return nodules, z_ct_max


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


@dataclass
class SeriesResult:
    patient_id: str
    study_description: str
    accession_number: str
    series_description: str
    orthanc_series_id: str
    uploaded_instance_id: str
    nodules: list[Nodule] = field(default_factory=list)
    info_text: str = ""


def generate_markdown(results: list[SeriesResult], date: str) -> str:
    lines = [
        "# Pulmonary nodule segmentation report",
        f"**Date:** {date}  ",
        f"**Series processed:** {len(results)}",
        "",
    ]

    for r in results:
        lines += [
            "---",
            f"## Patient `{r.patient_id}` — {r.study_description}",
            f"**Accession:** {r.accession_number}  ",
            f"**Series:** {r.series_description}  ",
            f"**Orthanc series ID:** `{r.orthanc_series_id}`  ",
            f"**SEG uploaded:** `{r.uploaded_instance_id}`  ",
            "",
        ]

        if r.nodules:
            lines += [
                f"### {len(r.nodules)} nodule(s) detected",
                "",
                "| # | Diameter | Center X (mm) | Center Y (mm) | Center Z (mm) | Z span (mm) |",
                "|---|----------|--------------|--------------|--------------|----------------|",
            ]
            for n in r.nodules:
                etendue = round(n.z_max - n.z_min, 1)
                lines.append(
                    f"| {n.number} | {n.diameter} | {n.x} | {n.y} | {n.z} | {etendue} |"
                )
            lines.append("")
        else:
            lines += ["*No nodule data extracted.*", ""]

    return "\n".join(lines)


def markdown_to_html(md: str, title: str = "Nodule report") -> str:
    # Markdown -> HTML conversion without external dependency
    import re

    html_lines = []
    in_table = False

    for line in md.splitlines():
        # Headings
        if line.startswith("### "):
            line = f"<h3>{line[4:]}</h3>"
        elif line.startswith("## "):
            line = f"<h2>{line[3:]}</h2>"
        elif line.startswith("# "):
            line = f"<h1>{line[2:]}</h1>"
        # HR
        elif line.strip() == "---":
            line = "<hr>"
        # Table
        elif line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                # separator row
                if not in_table:
                    in_table = True
                continue
            if not in_table:
                in_table = True
                tag = "th"
                html_lines.append("<table>")
            else:
                tag = "td"
            row = "".join(f"<{tag}>{c}</{tag}>" for c in cells)
            line = f"<tr>{row}</tr>"
        else:
            if in_table:
                html_lines.append("</table>")
                in_table = False
            # Bold
            line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", line)
            # Inline code
            line = re.sub(r"`([^`]+)`", r"<code>\1</code>", line)
            # Italic
            line = re.sub(r"\*(.+?)\*", r"<em>\1</em>", line)
            # Empty line → paragraph break
            if line.strip() == "":
                line = "<br>"

        html_lines.append(line)

    if in_table:
        html_lines.append("</table>")

    body = "\n".join(html_lines)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #222; }}
    h1 {{ border-bottom: 2px solid #333; padding-bottom: 8px; }}
    h2 {{ color: #1a5276; margin-top: 32px; }}
    h3 {{ color: #555; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
    th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
    th {{ background: #f0f4f8; font-weight: bold; }}
    tr:nth-child(even) {{ background: #fafafa; }}
    code {{ background: #f0f0f0; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }}
    hr {{ border: none; border-top: 1px solid #ddd; margin: 24px 0; }}
  </style>
</head>
<body>
{body}
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_pipeline(output_dir: Path, report_path: Path) -> None:
    client = OrthancClient()

    try:
        client.get("/system")
        logger.info("Connected to Orthanc: %s", Constants.ORTHANC_URL)
    except Exception as e:
        logger.error("Cannot reach Orthanc: %s", e)
        return

    # --- Step 1: retrieve UIDs from the bundled registry -------------------
    registry_entries = seg_registry.list_entries()
    logger.info("%d series in the bundled registry", len(registry_entries))

    # --- Step 2: search only these UIDs in Orthanc ------------------------
    # (avoids downloading all series)
    matched: list[tuple[str, str]] = []  # (series_instance_uid, orthanc_series_id)
    for series_uid in registry_entries:
        orthanc_ids = client.find_series_by_uid(series_uid)
        for oid in orthanc_ids:
            matched.append((series_uid, oid))
            logger.info("Match: UID ...%s -> Orthanc %s", series_uid[-16:], oid[:8])

    logger.info(
        "%d series to process (present in Orthanc AND in the registry)",
        len(matched),
    )

    if not matched:
        logger.warning("No series in common between Orthanc and the registry.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[SeriesResult] = []

    # --- Step 3: for each match, copy the SEG and upload -------------------
    for series_uid, orthanc_series_id in matched:
        series_info = client.get_series_info(orthanc_series_id)
        series_tags = series_info.get("MainDicomTags", {})
        series_desc = series_tags.get("SeriesDescription", "")

        study_info = client.get_study_info(series_info["ParentStudy"])
        study_tags = study_info.get("MainDicomTags", {})
        study_desc = study_tags.get("StudyDescription", "")
        accession = study_tags.get("AccessionNumber", "")

        patient_info = client.get_patient_info(study_info["ParentPatient"])
        patient_id = patient_info.get("MainDicomTags", {}).get(
            "PatientID", orthanc_series_id[:8]
        )

        logger.info("Processing: patient=%s | %s", patient_id, series_desc)

        # Direct lookup in the registry (no download needed)
        seg_path = seg_registry.lookup(series_uid)
        info_text = seg_registry.lookup_info(series_uid)

        if seg_path is None:
            logger.error("SEG not found for UID %s", series_uid)
            continue

        # Copy the SEG to output_dir
        dest_dir = output_dir / patient_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / f"output-seg-{orthanc_series_id[:8]}.dcm"
        shutil.copy2(str(seg_path), str(dest_file))

        # Upload to Orthanc
        upload_result = client.upload_file(dest_file)
        uploaded_id = upload_result.get("ID", "?")
        status = upload_result.get("Status", "?")
        logger.info("  SEG uploaded: %s (status: %s)", uploaded_id, status)

        # Extract nodules from the SEG
        nodules, _ = extract_nodules(seg_path, info_text)

        results.append(
            SeriesResult(
                patient_id=patient_id,
                study_description=study_desc,
                accession_number=accession,
                series_description=series_desc,
                orthanc_series_id=orthanc_series_id,
                uploaded_instance_id=uploaded_id,
                nodules=nodules,
                info_text=info_text or "",
            )
        )

    # --- Step 4: generate the report ----------------------------------------
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    md = generate_markdown(results, date_str)
    html = markdown_to_html(md)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html, encoding="utf-8")
    logger.info("\nReport generated: %s", report_path)
    logger.info("Done. %d SEG(s) processed.", len(results))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract SEGs from the bundled registry, upload to Orthanc, and generate an HTML report."
    )
    parser.add_argument(
        "--output",
        default="results",
        help="Output directory for SEGs (default: results/)",
    )
    parser.add_argument(
        "--report",
        default="results/report.html",
        help="Path for the HTML report (default: results/report.html)",
    )
    args = parser.parse_args(argv)

    run_pipeline(Path(args.output), Path(args.report))


if __name__ == "__main__":
    main()
