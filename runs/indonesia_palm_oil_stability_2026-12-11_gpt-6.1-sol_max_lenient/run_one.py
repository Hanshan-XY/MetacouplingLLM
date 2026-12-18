#!/usr/bin/env python3
"""One repeat of the paper's Indonesian palm oil run.

Same query and settings as scripts/trace_pipeline.py, which produced
runs/indonesia_palm_oil_2026-11-16_gpt-6.1-sol_max_lenient_full-extraction (the run
the paper describes). The trace goes to <run_dir>/turn1/. Every OpenAI response is
also logged to <run_dir>/served_models.json (the model that actually answered),
because the trace records only the model that was requested. The API key is read
from OPENAI_API_KEY, or else from the repository's .env file.

usage: python -X utf8 run_one.py <run_dir>
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

QUERY = "Impact of palm oil production and exports in Indonesia on sustainability"
MODEL = "gpt-6.1-sol"
REASONING_EFFORT = "max"
ADJACENCY = {"de_facto_borders": True, "coupling_standard": "lenient", "maritime_adjacency": True}
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def load_key() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            if k.strip() == "OPENAI_API_KEY":
                os.environ["OPENAI_API_KEY"] = v.strip().strip('"').strip("'")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not found")


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    load_key()
    os.environ.setdefault("MPLBACKEND", "Agg")

    from openai import OpenAI
    from metacouplingllm import MetacouplingAssistant, OpenAIAdapter

    client = OpenAI()
    served: list[dict] = []

    def record(name, fn):
        def wrapper(*args, **kwargs):
            r = fn(*args, **kwargs)
            served.append({
                "call": name,
                "requested": kwargs.get("model"),
                "served": getattr(r, "model", None),
                "status": getattr(r, "status", None),
                "id": getattr(r, "id", None),
                "t": round(time.time(), 1),
            })
            return r
        return wrapper

    client.responses.create = record("responses.create", client.responses.create)
    client.responses.retrieve = record("responses.retrieve", client.responses.retrieve)
    client.chat.completions.create = record("chat.completions.create", client.chat.completions.create)

    llm = OpenAIAdapter(client, model=MODEL, reasoning_effort=REASONING_EFFORT)
    assistant = MetacouplingAssistant(
        llm_client=llm,
        rag_corpus="bundled",
        rag_max_chunks_per_paper=5,
        web_search=True,
        web_search_max_results=25,
        auto_map=True,
        verbose=True,
        coupling_analysis=True,
        trace=True,
        trace_dir=run_dir,
        **ADJACENCY,
    )
    t0 = time.perf_counter()
    try:
        result = assistant.analyze(QUERY)
    finally:
        (run_dir / "served_models.json").write_text(json.dumps(served, indent=1), encoding="utf-8")
    wall = time.perf_counter() - t0
    trace = result.trace
    summary = {
        "wall_clock_s": round(wall, 1),
        "llm_calls_captured": len(trace.calls) if trace else None,
        "total_tokens": trace.total_tokens if trace else None,
        "map_present": result.map is not None,
        "served_models": sorted({s["served"] for s in served if s["served"]}),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("SUMMARY", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
