#!/usr/bin/env python3
"""Re-parse saved runs with another parser version (no model calls).

The runs were made with metacouplingllm 0.3.0; reparsed/ holds them re-parsed with
the parser of 0.3.1, which keeps a candidate spillover system under a heading such
as "Spillover System — candidate: Malaysia" apart from the system before it.

For each run, the main analysis text saved in turn1/06_parsed_analysis.md
("raw_text") is parsed again with the package found on PYTHONPATH, and the
country-level validation is re-run with the run's settings (national mode,
de facto borders, lenient, maritime adjacency). The map's countries are the saved
map data, adjusted only where the map step that follows the analysis's systems
(_reconcile_map_countries) gives different countries under the new parse than
under the parse the run used. Output: <out_dir>/<run>/turn1/06_parsed_analysis.md,
in the trace's format, for stability_tables.py.

usage: python -X utf8 reparse.py <new_src_dir> <old_src_dir> <out_dir> <run> [<run> ...]
  e.g. with src/ of v0.3.1 on PYTHONPATH:
  python -X utf8 reparse.py <v0.3.1>/src <v0.3.0>/src reparsed run_01 run_03 ...
"""
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
expected_src, old_src, out_dir = (Path(x).resolve() for x in sys.argv[1:4])
runs = sys.argv[4:]

import metacouplingllm  # noqa: E402

assert Path(metacouplingllm.__file__).resolve().is_relative_to(expected_src), metacouplingllm.__file__
from metacouplingllm.core import MetacouplingAssistant  # noqa: E402
from metacouplingllm.llm.parser import parse_analysis  # noqa: E402


def extraction(run: str) -> dict:
    """The map-data extraction's own countries, from the saved call (07)."""
    t = (here / run / "turn1" / "07_llm_call_map_extraction.md").read_text(encoding="utf-8")
    for m in reversed(list(re.finditer(r"\{", t))):
        try:
            obj, _ = json.JSONDecoder().raw_decode(t[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and "receiving_countries" in obj:
            return obj
    raise ValueError(f"no extraction JSON in {run}")


def reconcile(src: Path, raw: str, ext: dict) -> tuple[list, list]:
    """_reconcile_map_countries under the parser in *src*, in its own process."""
    code = (
        "import json,sys;from metacouplingllm.core import MetacouplingAssistant as M;"
        "from metacouplingllm.llm.parser import parse_analysis as p;"
        "d=json.load(sys.stdin);r=M._reconcile_map_countries(p(d['raw']),d['f'],d['r'],d['s'],d['a']);"
        "print(json.dumps([r[1],r[2]]))"
    )
    payload = json.dumps({"raw": raw, "f": ext.get("focal_country"), "r": list(ext.get("receiving_countries") or []),
                          "s": list(ext.get("spillover_countries") or []), "a": ext.get("adm1_region")})
    env = {**__import__("os").environ, "PYTHONPATH": str(src), "PYTHONHASHSEED": "0"}
    out = subprocess.run([sys.executable, "-X", "utf8", "-c", code], input=payload, capture_output=True,
                         text=True, encoding="utf-8", env=env, check=True).stdout.strip().splitlines()[-1]
    return tuple(json.loads(out))


for run in runs:
    t = (here / run / "turn1" / "06_parsed_analysis.md").read_text(encoding="utf-8")
    saved = json.loads(re.search(r"```json\n(.*?)\n```", t, re.S).group(1))
    raw = saved["raw_text"]
    parsed = parse_analysis(raw)
    MetacouplingAssistant._validate_pericoupling(
        parsed, national_mode=True, de_facto_borders=True,
        coupling_standard="lenient", maritime_adjacency=True)
    ext = extraction(run)
    old_rec, old_spl = reconcile(old_src, raw, ext)
    new_rec, new_spl = reconcile(expected_src, raw, ext)
    md = json.loads(json.dumps(saved["map_data"]))
    for key, old, new in (("receiving_countries", old_rec, new_rec), ("spillover_countries", old_spl, new_spl)):
        lst = [c for c in md.get(key) or [] if c not in set(old) - set(new)]
        lst += [c for c in new if c not in set(old) and c not in lst and len(c) == 3]
        md[key] = lst
    d = dataclasses.asdict(parsed)
    d["map_data"] = md
    dest = out_dir / run / "turn1"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "06_parsed_analysis.md").write_text(
        "# 06 — Parsed analysis (re-parsed)\n\nRe-parsed from the saved raw_text by reparse.py "
        "(no model calls).\n\n```json\n" + json.dumps(d, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8")
    changed = (md.get("receiving_countries") != saved["map_data"].get("receiving_countries")
               or md.get("spillover_countries") != saved["map_data"].get("spillover_countries"))
    print(f"{run}: note={parsed.country_pericoupling_info.get('note')[:60]!r} map countries changed: {changed}")
