#!/usr/bin/env python
"""Two sensitivity checks of the regional results (the paper's Tables S6 and S8).

  A. maritime adjacency on (as in Tables 4 and 5) vs off: regional pericoupled and
     telecoupled shares, MFE and ENP_T, and the flows whose label changes;
  B. small partners: PFCI, TFCI, ENP_P and ENP_T after dropping, within each EEZ and
     coupling type, the fishing nations with less than 1% or 5% of that type's catch
     (regional means keep the catch weights of the complete data).

Both reuse step 02's labelling and step 03's regional weighting, and first check that
the maritime-on run reproduces the committed outputs/regional_indicators.csv (Table 5).

Writes outputs/maritime_sensitivity.csv and outputs/small_partner_sensitivity.csv.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd

from metacouplingllm.indicators import summarize_metacoupling

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
COLS = ["IFS", "PFS", "TFS", "MFE", "PFCI", "TFCI", "ENP_P", "ENP_T"]


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step02 = _load("step02", "02_compute_indicators.py")
step03 = _load("step03", "03_analysis.py")
REGION = {k: v["grp"] for k, v in json.loads((HERE / "data" / "eez_region.json").read_text(encoding="utf-8")).items()}


def labelled(maritime: bool) -> pd.DataFrame:
    """Step 02's labels, with maritime adjacency switched as asked (all else as in step 02)."""
    real = step02.build_adjacency
    step02.build_adjacency = lambda pairs, **kw: real(pairs, **{**kw, "maritime_adjacency": maritime})
    try:
        return step02.label_flows(pd.read_csv(HERE / "data" / "fishing_edge_table.csv"), step02.load_codes())
    finally:
        step02.build_adjacency = real


def indicators(classified: pd.DataFrame) -> pd.DataFrame:
    return summarize_metacoupling(classified, system_col="focal_system_id", partner_col="partner",
                                  coupling_col="coupling_type", weight_col="flow_value", group_cols=None)


def regional(ind: pd.DataFrame, weights: pd.Series | None = None) -> pd.DataFrame:
    ind = ind.copy()
    ind["region"] = ind["focal_system_id"].map(REGION)
    ind = ind[ind["region"].notna()]
    ind["W"] = ind["focal_system_id"].map(weights) if weights is not None else ind["F_total"]
    rows = []
    for region, sub in ind.groupby("region"):
        row = {"region": region}
        for col in COLS:
            row[col] = step03.weighted_mean(sub[col], sub["W"])
        row["mean_n_T"] = step03.weighted_mean(sub["n_T"].where(sub["n_T"] > 0), sub["W"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("region")


def main() -> None:
    on = labelled(True)
    ind_on = indicators(on)
    reg_on = regional(ind_on)
    table5 = pd.read_csv(OUT / "regional_indicators.csv").set_index("region")
    diff = (reg_on[COLS] - table5.loc[reg_on.index, COLS]).abs().max().max()
    assert diff < 1e-9, f"maritime-on run does not reproduce Table 5 (max difference {diff})"
    order = list(table5.index)

    # A. maritime adjacency off
    off = labelled(False)
    reg_off = regional(indicators(off))
    changed = on["coupling_type"].values != off["coupling_type"].values
    moved = on.loc[changed, "flow_value"].sum()
    print(f"Maritime adjacency off: {changed.sum()} of {len(on)} flows change label "
          f"({moved / 1e6:.1f} of {on['flow_value'].sum() / 1e6:.1f} Mt, "
          f"{100 * moved / on['flow_value'].sum():.1f}% of catch), all from pericoupled to telecoupled: "
          f"{bool((on.loc[changed, 'coupling_type'] == 'P').all() and (off.loc[changed, 'coupling_type'] == 'T').all())}")
    maritime = pd.DataFrame({f"{c}_{k}": tab[c] for k, tab in (("on", reg_on), ("off", reg_off))
                             for c in ("PFS", "TFS", "MFE", "ENP_T")}).loc[order]
    maritime.to_csv(OUT / "maritime_sensitivity.csv")

    # B. small partners
    weights = ind_on.set_index("focal_system_id")["F_total"]
    tables = {"all": reg_on}
    for threshold in (0.01, 0.05):
        total = on.groupby(["focal_system_id", "coupling_type"])["flow_value"].transform("sum")
        keep = (on["coupling_type"] == "I") | (on["flow_value"] / total >= threshold)
        tables[f"min{round(100 * threshold)}pct"] = regional(indicators(on[keep]), weights)
        print(f"Dropping partners below {threshold:.0%} of their EEZ's type catch: {(~keep).sum()} flows, "
              f"{on.loc[~keep, 'flow_value'].sum() / 1e6:.2f} Mt")
    small = pd.DataFrame({f"{c}_{k}": tab[c] for k, tab in tables.items()
                          for c in ("PFCI", "TFCI", "ENP_P", "ENP_T", "mean_n_T")}).loc[order]
    small.to_csv(OUT / "small_partner_sensitivity.csv")
    for col in ("TFCI", "ENP_T", "PFCI", "ENP_P"):
        d = (small[f"{col}_min1pct"] - small[f"{col}_all"]).abs()
        print(f"  {col}: largest regional change at the 1% threshold {d.max():.3f} ({d.idxmax()})")
    print("Wrote outputs/maritime_sensitivity.csv and outputs/small_partner_sensitivity.csv")


if __name__ == "__main__":
    main()
