#!/usr/bin/env python3
"""
Pre-compute LLM outputs for all patients and store them in data/llm_cache.json.

Run once with a valid MISTRAL_API_KEY to populate the cache. After that, the
Gradio app can display full results without any API calls.

Usage:
    uv run python scripts/precompute_cache.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

import json

from app import (
    LLM_CACHE_FILE,
    _load_llm_cache,
    _patient_ids,
    _save_llm_cache,
    agent_judge_structure,
    agent_retrieve_patient_data,
    agent_synthesise_evolution,
)


def main() -> None:
    patient_ids = _patient_ids()
    if not patient_ids:
        print("No patients found in findings_validation.json")
        return

    cache = _load_llm_cache()
    print(f"Existing cache: {len(cache)} entries")
    print(f"Patients to process: {patient_ids}\n")

    for pid in patient_ids:
        print(f"{'='*60}")
        print(f"Patient {pid}")
        print(f"{'='*60}")

        # Step 1: retrieve patient data (no LLM, just data loading)
        try:
            patient_data = agent_retrieve_patient_data(pid)
        except Exception as e:
            print(f"  [ERROR] Data retrieval failed: {e}")
            continue

        visits = patient_data["visits"]
        n_validated = sum(len(v["validated_findings"]) for v in visits)
        print(f"  {len(visits)} visit(s), {n_validated} validated finding(s)")

        if n_validated == 0:
            print("  No validated findings — skipping LLM calls.")
            continue

        # Step 2: judge (LLM call, cached)
        judge_key = f"judge:{pid}"
        if judge_key in cache:
            print(f"  Judge: cached ({cache[judge_key]['structure']})")
            structure = cache[judge_key]["structure"]
            reasoning = cache[judge_key]["reasoning"]
        else:
            print("  Judge: calling Mistral...")
            structure, reasoning = agent_judge_structure(pid, visits)
            print(f"  Judge: {structure} — {reasoning}")

        # Step 3: evolution synthesis (LLM call, cached)
        evo_key = f"evolution:{pid}:{structure}"
        if evo_key in cache:
            print(f"  Evolution: cached ({len(cache[evo_key].get('lesions', []))} lesions)")
        else:
            print("  Evolution: calling Mistral...")
            evolution = agent_synthesise_evolution(pid, visits, structure)
            print(f"  Evolution: {len(evolution.lesions)} lesion(s)")

        # Step 4: final report (LLM call, cached)
        # We import and call the internal LLM part directly
        report_key = f"report:{pid}:{structure}"
        if report_key in cache:
            print(f"  Report: cached ({len(cache[report_key])} chars)")
        else:
            print("  Report: calling Mistral...")
            from app import _generate_latest_report

            _generate_latest_report(patient_data, structure)
            # The function writes to cache internally
            cache = _load_llm_cache()
            if report_key in cache:
                print(f"  Report: generated ({len(cache[report_key])} chars)")
            else:
                print("  Report: generation may have failed (check errors above)")

        print()

    cache = _load_llm_cache()
    print(f"Done. Cache now has {len(cache)} entries → {LLM_CACHE_FILE}")


if __name__ == "__main__":
    main()
