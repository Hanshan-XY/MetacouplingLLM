#!/usr/bin/env python3
"""Run-to-run variability of the palm oil analysis: every number in Section 4.4,
Fig. 3 and Supplementary Tables S1-S4 of the paper, from the saved runs.

Reads, for each run in RUNS:
  <run>/turn1/01_web_results_raw.md      the 25 web sources the model returned
  <run>/turn1/03_web_structured_signals.md  receiving systems in the web evidence
  <run>/turn1/04_rag_chunks.md           the literature passages retrieved
  reparsed/<run>/turn1/06_parsed_analysis.md  the analysis, parsed by reparse.py
and the Section 4.2 run (SECTION_42). No model calls: the specific causes, effects
and agents are compared with a local embedding model (BAAI/bge-base-en-v1.5 through
fastembed, a dependency of the package). Writes stability_tables.md.

usage: python -X utf8 stability_tables.py
"""
from __future__ import annotations

import itertools
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
SECTION_42 = HERE.parent / "indonesia_palm_oil_2026-11-16_gpt-6.1-sol_max_lenient_full-extraction"
RUNS = ["run_01", "run_03", "run_05", "run_07", "run_08", "run_10", "run_11", "run_12", "run_13", "run_14"]
SECTIONS = ("intracoupling", "pericoupling", "telecoupling")
KINDS = ("causes", "effects", "agents")
THRESHOLDS = (0.75, 0.80, 0.85)
PRIMARY = 0.80
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
# Candidate spillover systems are named in free text ("Malaysian producing
# landscapes", "Malaysia — candidate for export-linked effects"); they are counted
# by the place each name mentions.
PLACES = {"Malaysia": r"Malaysia", "Pakistan": r"Pakistan", "Singapore": r"Singapore",
          "Kalimantan": r"Kalimantan"}


# ---------------------------------------------------------------- loading
def parsed(folder: Path) -> dict:
    t = (folder / "turn1" / "06_parsed_analysis.md").read_text(encoding="utf-8")
    return json.loads(re.search(r"```json\n(.*?)\n```", t, re.S).group(1))


def json_block(path: Path) -> dict:
    t = path.read_text(encoding="utf-8")
    return json.loads(re.search(r"```json\n(.*?)\n```", t, re.S).group(1))


def web_urls(run: str) -> list[str]:
    t = (HERE / run / "turn1" / "01_web_results_raw.md").read_text(encoding="utf-8")
    return [m.group(1) for m in re.finditer(r"(?m)^\| `url` \| (\S+) \|\s*$", t)]


def passages(run: str) -> set[tuple[str, str]]:
    """(paper key, chunk index) of each retrieved literature passage."""
    t = (HERE / run / "turn1" / "04_rag_chunks.md").read_text(encoding="utf-8")
    keys = re.findall(r"(?m)^### Chunk \d+ — `([^`]+)`", t)
    idx = re.findall(r"(?m)^\| `chunk_index` \| (\S+) \|", t)
    assert len(keys) == len(idx), run
    return set(zip(keys, idx))


# ---------------------------------------------------------------- features
def jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def norm_url(u: str) -> str:
    """Scheme, www., fragment, utm_* parameters and a trailing slash ignored; the
    query string re-encoded, so %2F and / compare equal."""
    s = urlsplit(u.strip())
    host = s.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    q = [(k, v) for k, v in parse_qsl(s.query) if not k.lower().startswith("utm_")]
    return host + s.path.rstrip("/") + ("?" + urlencode(q) if q else "")


def domain(u: str) -> str:
    """Registrable domain (subdomains grouped; two-part country suffixes kept)."""
    host = urlsplit(u.strip()).netloc.lower().split(":")[0]
    host = host[4:] if host.startswith("www.") else host
    parts = host.split(".")
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in {
            "co", "com", "gov", "go", "ac", "or", "org", "net", "edu", "gob"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def partners(j: dict) -> dict[str, tuple[str, str | None]]:
    """Partner name -> (coupling label, ISO code or None) from the validation block."""
    out = {}
    for part in ((j.get("country_pericoupling_info") or {}).get("pair_results") or "").split(";"):
        m = re.search(r"↔\s*(.+?)(?:\s*\(at sea\))?:\s*([A-Z]+)\s*$", part.strip())
        if m:
            iso = re.search(r"\(([A-Z]{3})\)", m.group(1))
            name = re.sub(r"\s*\((?:[A-Z]{3})\)", "", m.group(1)).strip()
            out[name] = (m.group(2), iso.group(1) if iso else None)
    return out


def categories(j: dict, section: str, kind: str) -> set[str]:
    sec = j.get(section) or {}
    if kind == "agents":
        return {a.get("level") for a in sec.get("agents") or []} - {None, ""}
    return set((sec.get(kind) or {}).keys())


def clean(t: str) -> str:
    t = re.sub(r"\[T\d+:W?\d+\]", "", t).replace("**", "")
    return re.sub(r"\s+", " ", t).strip()


def items(j: dict) -> list[dict]:
    """Every cause, effect and agent as text: citation markers and bold removed; an
    agent is its name and role joined by a spaced em dash."""
    out = []
    for s in SECTIONS:
        sec = j.get(s) or {}
        for kind in ("causes", "effects"):
            for cat, lst in (sec.get(kind) or {}).items():
                out += [{"section": s, "kind": kind, "text": clean(x)} for x in lst]
        out += [{"section": s, "kind": "agents",
                 "text": clean(f"{a.get('name', '')} — {a.get('description', '')}")}
                for a in sec.get("agents") or []]
    return out


def embed(texts: list[str]) -> np.ndarray:
    from fastembed import TextEmbedding
    v = np.array(list(TextEmbedding(EMBEDDING_MODEL).embed(texts)), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def match_rate(A: np.ndarray, B: np.ndarray, tau: float) -> float:
    """Share of A's items with a match in B and of B's with one in A, averaged."""
    S = A @ B.T
    return ((S.max(axis=1) >= tau).mean() + (S.max(axis=0) >= tau).mean()) / 2


def clusters(V: np.ndarray, tau: float) -> list[list[int]]:
    """Average-linkage clustering: merge while the mean similarity of the closest
    two clusters is at least tau (a cosine distance cutoff of 1 - tau)."""
    S = V @ V.T
    cl = [[i] for i in range(len(V))]
    while True:
        best, pair = -1.0, None
        for x, y in itertools.combinations(range(len(cl)), 2):
            s = float(S[np.ix_(cl[x], cl[y])].mean())
            if s > best:
                best, pair = s, (x, y)
        if pair is None or best < tau:
            return cl
        x, y = pair
        cl[x] += cl[y]
        del cl[y]


def mean(xs) -> float:
    return statistics.mean(xs)


def by_count(c: Counter) -> list[tuple[str, int]]:
    """Most frequent first; ties by name, so the output does not depend on set order."""
    return sorted(c.items(), key=lambda z: (-z[1], str(z[0])))


# ---------------------------------------------------------------- main
def main() -> None:
    reps = {r: parsed(HERE / "reparsed" / r) for r in RUNS}
    orig = parsed(SECTION_42)
    pairs = list(itertools.combinations(RUNS, 2))
    n = len(RUNS)
    L = [
        "# Run-to-run variability of the palm oil analysis",
        "",
        "Written by stability_tables.py from the ten runs (" + ", ".join(RUNS) + "), re-parsed "
        "in reparsed/, and the Section 4.2 run (../" + SECTION_42.name + "). Among the "
        f"repeats, means are over the {len(pairs)} pairs of runs; against Section 4.2, over "
        f"the {n} pairs that include it.",
    ]

    # -- evidence retrieval (Table S2 Panel A; Fig. 3a; Section 4.4)
    P = {r: passages(r) for r in RUNS}
    U = {r: {norm_url(u) for u in web_urls(r)} for r in RUNS}
    D = {r: {domain(u) for u in web_urls(r)} for r in RUNS}
    L += ["", "## Evidence retrieval (Table S2 Panel A; Fig. 3a)", "",
          "| Evidence | Per run | Distinct across runs | Mean Jaccard similarity |", "|---|---|---|---|"]
    for name, sets in (("Literature passages", P), ("Web pages", U), ("Web domains", D)):
        per = sorted({len(s) for s in sets.values()})
        L.append(f"| {name} | {'–'.join(map(str, (per[0], per[-1]))) if len(per) > 1 else per[0]} | "
                 f"{len(set().union(*sets.values()))} | {mean(jaccard(sets[a], sets[b]) for a, b in pairs):.2f} |")

    # -- systems (Table S2 Panel A; Fig. 3a)
    focal = Counter(f"{(j.get('map_data') or {}).get('focal_country')}, "
                    f"{(j.get('country_pericoupling_info') or {}).get('mode')}" for j in reps.values())
    part = {r: partners(j) for r, j in reps.items()}
    labels = Counter((p, lab) for r in RUNS for p, (lab, _) in part[r].items())
    orig_part = partners(orig)
    spill = Counter()
    unplaced = []
    for r, j in reps.items():
        found = set()
        for s in SECTIONS:
            for x in (j.get(s) or {}).get("systems") or []:
                if "spill" in str(x.get("role", "")).lower():
                    hit = [k for k, p in PLACES.items() if re.search(p, x.get("name") or "")]
                    found.update(hit)
                    if not hit:
                        unplaced.append((r, x.get("name")))
        spill.update(found)
    notes = Counter((j.get("country_pericoupling_info") or {}).get("note") for j in reps.values())
    web_rec = matched = 0
    unmatched = []
    for r in RUNS:
        sig = json_block(HERE / r / "turn1" / "03_web_structured_signals.md")
        codes = {c for c in (x.get("country") for x in sig.get("receiving_systems") or []) if c}
        names = set(part[r]) | {iso for _, iso in part[r].values() if iso}
        for c in sorted(codes):
            web_rec += 1
            if c in names:
                matched += 1
            else:
                unmatched.append((r, c))
    L += ["", "## Systems (Table S2 Panel A; Fig. 3a)", "",
          "Focal system (country, mode): " + "; ".join(f"{k} ({v})" for k, v in focal.items()), "",
          "| Partner | Label | Runs | In Section 4.2 |", "|---|---|---|---|"]
    for (p, lab), k in sorted(labels.items(), key=lambda z: (-z[1], z[0][0])):
        L.append(f"| {p} | {lab} | {k} | {'yes' if p in orig_part else ''} |")
    L += ["", "Candidate spillover systems (runs naming one in each place): "
          + "; ".join(f"{k} ({v})" for k, v in by_count(spill))
          + (f"; not placed: {unplaced}" if unplaced else ""),
          "", "Validation notes: " + "; ".join(f"{k!r} ({v})" for k, v in notes.items()),
          "", f"Receiving systems in the web evidence (each counted once per run): {web_rec}; "
          f"named as partners in the same run: {matched}; not named: {unmatched}"]

    # -- flow and agent categories, mapped flows (Table S2 Panels B and C)
    L += ["", "## Flow categories, agent categories and mapped flows (Table S2 Panels B and C)", "",
          "| Coupling type | Flow categories (runs) | Agent categories (runs) |", "|---|---|---|"]
    for s in SECTIONS:
        fc = Counter(c for j in reps.values()
                     for c in {f.get("category") for f in (j.get(s) or {}).get("flows") or []} - {None})
        ac = Counter(c for j in reps.values() for c in categories(j, s, "agents"))
        L.append(f"| {s} | " + ", ".join(f"{k} {v}" for k, v in by_count(fc)) + " | "
                 + ", ".join(f"{k} {v}" for k, v in by_count(ac)) + " |")
    mf = Counter()
    for j in reps.values():
        mf.update({(f.get("category"), f.get("source") or f.get("source_supranational"),
                    f.get("target") or f.get("target_supranational"), bool(f.get("bidirectional")))
                   for f in (j.get("map_data") or {}).get("flows") or []})
    L += ["", "| Mapped flow (category, source, target, bidirectional) | Runs |", "|---|---|"]
    L += [f"| {f[0]}, {f[1]} → {f[2]}{', bidirectional' if f[3] else ''} | {k} |"
          for f, k in sorted(mf.items(), key=lambda z: (-z[1], str(z[0]))) if k >= 2]

    # -- embeddings
    rep_items = [dict(x, run=r) for r in RUNS for x in items(reps[r])]
    orig_items = items(orig)
    V = embed([x["text"] for x in rep_items] + [x["text"] for x in orig_items])
    VR, VO = V[:len(rep_items)], V[len(rep_items):]

    def group(section, kind, run=None):
        if run == "orig":
            return VO[[i for i, x in enumerate(orig_items) if x["section"] == section and x["kind"] == kind]]
        return VR[[i for i, x in enumerate(rep_items)
                   if x["section"] == section and x["kind"] == kind and (run is None or x["run"] == run)]]

    def rates(section, kind, tau):
        among = [match_rate(group(section, kind, a), group(section, kind, b), tau) for a, b in pairs
                 if len(group(section, kind, a)) and len(group(section, kind, b))]
        vs = [match_rate(group(section, kind, "orig"), group(section, kind, r), tau) for r in RUNS
              if len(group(section, kind, "orig")) and len(group(section, kind, r))]
        return mean(vs), mean(among)

    # -- agreement (Table S1; Fig. 3b)
    ps = {r: set(part[r]) for r in RUNS}
    pv = [jaccard(set(orig_part), ps[r]) for r in RUNS]
    pa = [jaccard(ps[a], ps[b]) for a, b in pairs]
    L += ["", "## Agreement with Section 4.2 and among the repeats (Table S1; Fig. 3b)", "",
          f"Partner sets: vs. Section 4.2 {mean(pv):.2f} (range {min(pv):.2f}–{max(pv):.2f}); "
          f"among repeats {mean(pa):.2f} (range {min(pa):.2f}–{max(pa):.2f}).", "",
          f"| Coupling type | Component | Jaccard vs. 4.2 | Jaccard among | Match rate vs. 4.2 (%) | "
          f"Match rate among (%) | Items in 4.2 / repeats |", "|---|---|---|---|---|---|---|"]
    for s in SECTIONS:
        for kind in KINDS:
            jv = mean(jaccard(categories(orig, s, kind), categories(reps[r], s, kind)) for r in RUNS)
            ja = mean(jaccard(categories(reps[a], s, kind), categories(reps[b], s, kind)) for a, b in pairs)
            mv, ma = rates(s, kind, PRIMARY)
            L.append(f"| {s} | {kind} | {jv:.2f} | {ja:.2f} | {100 * mv:.0f} | {100 * ma:.0f} | "
                     f"{len(group(s, kind, 'orig'))} / {len(group(s, kind))} |")

    # -- thresholds (Table S4)
    L += ["", "## Mean match rate among the repeats by cosine similarity threshold (Table S4)", "",
          "| Coupling type | Component | " + " | ".join(f"{t:.2f}" for t in THRESHOLDS) + " |",
          "|---|---|" + "---|" * len(THRESHOLDS)]
    for s in SECTIONS:
        for kind in KINDS:
            L.append(f"| {s} | {kind} | " + " | ".join(f"{100 * rates(s, kind, t)[1]:.0f}" for t in THRESHOLDS) + " |")

    # -- recurrence (Table S3; Fig. 3c)
    L += ["", f"## Recurrence of analytical points, clusters at similarity {PRIMARY:.2f} (Table S3; Fig. 3c)", "",
          "| Coupling type | Component | Points | 1–2 runs | 3–7 runs | 8–10 runs |", "|---|---|---|---|---|---|"]
    tops = []
    tot = Counter()
    for s in SECTIONS:
        for kind in KINDS:
            idx = [i for i, x in enumerate(rep_items) if x["section"] == s and x["kind"] == kind]
            cl = [[idx[k] for k in c] for c in clusters(VR[idx], PRIMARY)]
            cov = [len({rep_items[i]["run"] for i in c}) for c in cl]
            row = (len(cl), sum(c <= 2 for c in cov), sum(3 <= c <= 7 for c in cov), sum(c >= 8 for c in cov))
            tot.update(dict(zip(("points", "1-2", "3-7", "8-10"), row)))
            L.append(f"| {s} | {kind} | " + " | ".join(map(str, row)) + " |")
            ranked = sorted(zip(cl, cov), key=lambda z: -z[1])
            shown = [z for z in ranked if z[1] >= 8] or [z for z in ranked if z[1] == ranked[0][1]]
            for c, k in shown:
                S = VR[c] @ VR[c].T
                central = c[int(np.argmax(S.mean(axis=1)))]
                tops.append((s, kind, k, rep_items[central]["text"]))
    L.append(f"| all | all | {tot['points']} | {tot['1-2']} | {tot['3-7']} | {tot['8-10']} |")
    L += ["", "Points made in eight or more runs (or, where there is none, the most frequent), with the "
          "item closest to the rest of its cluster (Table S3 Panel B):", "",
          "| Coupling type | Component | Runs | Representative item |", "|---|---|---|---|"]
    L += [f"| {s} | {kind} | {k} | {t.replace('|', '/')} |" for s, kind, k, t in tops]

    (HERE / "stability_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
