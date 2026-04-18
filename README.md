# ScanPilot

Agentic radiology pipeline that analyses lung CT scans with DICOM SEG nodule segmentation, generates structured clinical reports (Lung-RADS / RECIST) via Mistral LLM, and provides an interactive validation interface for radiologists.

**3rd place out of 25 teams** at [Unboxed 2026](https://www.unboxedhack.com/), a 30-hour AI hackathon bringing together students from France's top engineering schools. [[LinkedIn post]](https://www.linkedin.com/posts/comarquet_ai-healthcareai-medicalimaging-ugcPost-7436370352139587585-iQRh)

## Architecture

```
Orthanc (DICOM)  ──►  Nodule extraction (dcm-seg-nodules)
                             │
                             ▼
                      LLM Judge (Mistral)  ──►  Lung-RADS or RECIST?
                             │
                             ▼
                      Structured synthesis  ──►  Evolution report (HTML)
                             │
                             ▼
                      Human-in-the-loop validation (Gradio UI)
```

**4-step agentic pipeline:**

1. **Agent 1 — Retrieval & enrichment**: clinical reports + validated findings + SEG measurements, enriched with DICOM dates, anatomical lobes, inter-lesion spatial relationships, and diameter deltas.
2. **Agent 2 — LLM Judge**: Mistral selects the report structure (Lung-RADS or RECIST) based on clinical reports.
3. **Agent 3 — Structured synthesis**: Mistral generates a structured JSON (per-measurement interpretations, observations), merged into an `EvolutionReport`.
4. **Agent 4 — Final report**: generation of the latest visit report + evolution timeline.

## Stack

| Layer | Technology |
|-------|-----------|
| **Pipeline** | Python 3.13, pydicom, SimpleITK, MONAI, dcm-seg-nodules |
| **LLM** | Mistral (via LangChain), LangGraph, Langfuse |
| **Vector store** | PostgreSQL + pgvector (Docker) |
| **UI** | Gradio |
| **Tooling** | uv, ruff, ty, pytest, Make |

## Demo mode (no API key required)

The app ships with **pre-computed LLM outputs** (`data/llm_cache.json`) and
pre-computed pipeline data (`data/`), so it works fully offline — no Mistral API
key, no Orthanc server.

```bash
make install   # uv sync --dev
make app       # Gradio UI on http://localhost:7860
```

Select any patient and click **Analyze** — every LLM step (judge, evolution
synthesis, report generation) is served from the cache.

### Regenerating the cache

If you want to re-run the LLM calls (e.g. after changing prompts or data), you
need a [Mistral API key](https://console.mistral.ai/):

```bash
cp .env.example .env          # add your MISTRAL_API_KEY
uv run python scripts/precompute_cache.py
```

This calls Mistral for each patient and writes the results to
`data/llm_cache.json`. The Gradio app will then serve these new results without
any further API calls.

### Environment variables

| Variable | Description |
|----------|-------------|
| `MISTRAL_API_KEY` | Mistral AI API key (only needed to regenerate the cache) |
| `ORTHANC_URL` | Orthanc DICOM server URL (optional, for pipeline) |
| `ORTHANC_USERNAME` / `ORTHANC_PASSWORD` | Orthanc credentials |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Langfuse tracing (optional) |

## Project structure

```
scanpilot/
├── app.py                   # Gradio UI (radiologist interface)
├── unboxed_ai/              # Core Python package
│   ├── orthanc_pipeline.py  #   End-to-end pipeline (CT → SEG → report)
│   ├── report_generation.py #   LLM report generation (Lung-RADS / RECIST)
│   └── lib/                 #   Shared utilities (Orthanc client, vector store, etc.)
├── scripts/                 # Standalone CLI scripts
├── data/                    # Pre-computed pipeline data
│   ├── llm_cache.json       # Cached LLM outputs (demo mode)
│   ├── findings_validation.json
│   ├── nodules_export.json
│   └── export_nodules/      # CT+SEG overlay images
├── tests/                   # Pytest test suite
├── Makefile                 # Primary command interface
├── pyproject.toml           # Python project config (uv)
└── docker-compose.yml       # PostgreSQL + pgvector
```

## Development

```bash
make lint        # ruff check
make format      # ruff format
make typecheck   # ty check
make test        # pytest (unit tests only)
make check       # all of the above
```

## License

MIT
