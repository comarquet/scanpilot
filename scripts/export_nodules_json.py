"""
JSON export of the Nodule class for all DICOM segmentation files in the bundled registry.
Output: nodules_export.json

Anatomical region detection
---------------------------
There is no per-frame DICOM tag indicating the anatomical region.
BodyPartExamined is 'CHEST' even for TAP scans -> unusable.

This script uses two complementary sources:

1. StudyDescription -> if the scan is thorax-only (no "ABDOMEN"/"PELVIS"),
   all nodules are automatically marked as thoracic.

2. For TAP scans (Thorax-Abdomen-Pelvis), a Z threshold is computed:
   thoracic zone = Z >= Z_ct_max - thoracic_depth
   where Z_ct_max is the highest DICOM position (pulmonary apex).
   The adult thorax being ~20-25 cm, the default of 250 mm is conservative
   and covers virtually all clinical cases.

Options:
  --output FILE            Output file (default: nodules_export.json)
  --thoracic-only          Only include nodules in the thoracic zone
  --thoracic-depth FLOAT   Depth (mm) from the scan apex delimiting
                           the thoracic zone for TAP scans (default: 250 mm)
  --accession ACC          Process only this accession; merges with
                           the existing file (avoids reloading everything).
"""

import argparse
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import pydicom

from dcm_seg_nodules import registry as seg_registry
from unboxed_ai.orthanc_pipeline import extract_nodules

_NON_THORACIC_RE = re.compile(r"\b(ABDOMEN|ABDOM|PELVI[S]?)\b", re.IGNORECASE)
_THORACIC_RE = re.compile(
    r"\b(THORAX|THOR[AÀÂ]X|T[OÒÓ]RAX|CHEST|PULMON)\b", re.IGNORECASE
)


def scan_is_thorax_only(study_description: str) -> bool:
    """True if the StudyDescription indicates a thorax-only scan.

    "TC TORAX"                         -> True
    "TC TORAX, TC ABDOMEN, TC PELVIS"  -> False
    ""                                 -> False (unknown: Z filter for safety)

    Note: BodyPartExamined='CHEST' is present even on TAP scans -> ignored.
    """
    if not study_description:
        return False
    return bool(_THORACIC_RE.search(study_description)) and not bool(
        _NON_THORACIC_RE.search(study_description)
    )


def nodule_is_thoracic(
    z_min: float, z_ct_max: float, thoracic_depth: float, thorax_only: bool
) -> bool:
    """True if the nodule is in the thoracic zone.

    For thorax-only scans (thorax_only=True), all nodules are thoracic.
    For TAP scans, we check that the lower edge of the nodule (z_min) is within
    `thoracic_depth` mm from the scanner apex (z_ct_max).
    """
    if thorax_only:
        return True
    if math.isnan(z_ct_max):
        return True  # no Z reference: keep by default
    return z_min >= (z_ct_max - thoracic_depth)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output", default="data/nodules_export.json", help="Output JSON file"
    )
    parser.add_argument(
        "--thoracic-only",
        action="store_true",
        default=False,
        help="Only export nodules located in the thoracic zone",
    )
    parser.add_argument(
        "--thoracic-depth",
        type=float,
        default=250.0,
        metavar="MM",
        help=(
            "For TAP scans: depth in mm from the apex (Z_ct_max) "
            "delimiting the thoracic zone. Ignored for thorax-only scans "
            "detected via StudyDescription. (default: 250 mm)"
        ),
    )
    parser.add_argument(
        "--accession",
        type=str,
        default=None,
        metavar="ACC",
        help="Process only this accession; merges with the existing file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    accession_filter = (args.accession or "").strip() or None

    entries = seg_registry.list_entries()
    print(f"{len(entries)} SEG(s) found in the registry.")
    if accession_filter:
        print(f"Accession filter: {accession_filter!r}")
    if args.thoracic_only:
        print(
            f"Thoracic filter enabled (TAP depth: {args.thoracic_depth} mm). "
            "Thorax-only scans are detected automatically via StudyDescription."
        )

    export = []
    output_path = Path(args.output)

    for ct_series_uid in entries:
        seg_path = seg_registry.lookup(ct_series_uid)
        info_text = seg_registry.lookup_info(ct_series_uid)

        if seg_path is None:
            print(f"  [WARN] SEG not found for UID {ct_series_uid}")
            continue

        ds = pydicom.dcmread(str(seg_path), stop_before_pixels=True)
        patient_id = str(getattr(ds, "PatientID", "unknown"))
        accession = str(getattr(ds, "AccessionNumber", "")).strip()
        if accession_filter and accession != accession_filter:
            continue

        study_desc = str(getattr(ds, "StudyDescription", ""))

        thorax_only = scan_is_thorax_only(study_desc)
        scan_type = "thorax-only" if thorax_only else "TAP/multi-region"

        nodules, z_ct_max = extract_nodules(Path(seg_path), info_text)

        z_thoracic_min = (
            None
            if thorax_only or math.isnan(z_ct_max)
            else (z_ct_max - args.thoracic_depth)
        )

        nodule_dicts = []
        skipped = 0
        for n in nodules:
            thoracic = nodule_is_thoracic(
                n.z_min, z_ct_max, args.thoracic_depth, thorax_only
            )
            if args.thoracic_only and not thoracic:
                skipped += 1
                continue
            d = asdict(n)
            d["is_thoracic"] = thoracic
            nodule_dicts.append(d)

        export.append(
            {
                "patient_id": patient_id,
                "accession_number": accession,
                "seg_file": str(seg_path),
                "ct_series_uid": ct_series_uid,
                "study_description": study_desc,
                "scan_type": scan_type,
                "z_ct_max": round(z_ct_max, 1) if not math.isnan(z_ct_max) else None,
                "z_thoracic_min": round(z_thoracic_min, 1)
                if z_thoracic_min is not None
                else None,
                "nodule_count": len(nodule_dicts),
                "nodules": nodule_dicts,
            }
        )

        msg = f"  Patient {patient_id} | {scan_type} | {len(nodule_dicts)} nodule(s)"
        if skipped:
            msg += f" ({skipped} outside thoracic zone excluded)"
        print(msg)

    if accession_filter and output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            existing = json.load(f)
        if not isinstance(existing, list):
            existing = []
        existing = [
            e
            for e in existing
            if (e.get("accession_number") or "").strip() != accession_filter
        ]
        export = existing + export
        print(
            f"  Merged with existing file ({len(existing)} other series kept)."
        )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export, f, indent=2, ensure_ascii=False)

    print(f"\nExport complete -> {output_path} ({len(export)} series)")


if __name__ == "__main__":
    main()
