#!/usr/bin/env python
"""The indicators by decade (the paper's Table S7 and Fig. S2).

Re-reads Carlson et al.'s (2020) source tables year by year with step 00's parsers,
checks that summing over the years reproduces the pinned data/fishing_edge_table.csv,
gives each year's flow the label step 02 gave the pooled flow (present-day country
units and adjacency in every period), and computes the indicators separately for
the 1950s ... 2000s and for 2010-2014, aggregated by region as in step 03.

Needs the source tables (./source or CARLSON2020_SUPPLEMENT, as for step 00); without
them it is skipped. Writes outputs/decade_regional.csv.
"""

import importlib.util
import json
import os
import runpy
from collections import defaultdict
from pathlib import Path

import pandas as pd

from metacouplingllm.indicators import summarize_metacoupling

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
SRC_DIR = Path(os.environ.get("CARLSON2020_SUPPLEMENT", HERE / "source"))
BINS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2015]
DECADES = ["1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010-14"]


def main() -> None:
    if not (SRC_DIR / "Table S4.xlsx").exists():
        print(f"Source tables not found in {SRC_DIR}; skipping the decade analysis.")
        return
    step00 = runpy.run_path(str(HERE / "00_build_edge_table.py"))  # its parsers, not its main()
    spec = importlib.util.spec_from_file_location("step03", HERE / "03_analysis.py")
    step03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step03)

    catch = defaultdict(float)  # (year, EEZ, destination, Carlson type) -> t
    for year, eez, value in step00["iter_own"](SRC_DIR / "Table S4.xlsx"):
        catch[(int(float(year)), eez, f"{eez} (own)", "I")] += value
    for table, ctype in (("Table S6.xlsx", "P"), ("Table S8.xlsx", "T")):
        for year, eez, nation, value in step00["iter_blocks"](SRC_DIR / table):
            catch[(int(float(year)), eez, nation, ctype)] += value
    yearly = pd.DataFrame([(*k, v) for k, v in catch.items()],
                          columns=["year", "focal_system_id", "destination_id", "carlson_type", "flow_value"])
    yearly = yearly[yearly["flow_value"] != 0]

    pinned = pd.read_csv(HERE / "data" / "fishing_edge_table.csv")
    summed = yearly.groupby(["focal_system_id", "destination_id", "carlson_type"], as_index=False)["flow_value"].sum()
    summed = summed[summed["flow_value"] != 0]
    check = pinned.merge(summed, on=["focal_system_id", "destination_id", "carlson_type"], how="outer",
                         suffixes=("_pinned", "_years"), indicator=True)
    assert (check["_merge"] == "both").all(), "the yearly flows do not match the pinned edge table"
    assert (check["flow_value_pinned"] - check["flow_value_years"]).abs().max() < 1e-6
    print(f"Summed over the years, the {len(summed)} yearly flows reproduce the pinned edge table.")

    labels = pd.read_csv(OUT / "classified_edges.csv").set_index(["focal_system_id", "destination_id"])
    yearly = yearly.join(labels[["partner", "coupling_type"]], on=["focal_system_id", "destination_id"])
    assert yearly["coupling_type"].notna().all()
    yearly["decade"] = pd.cut(yearly["year"], bins=BINS, right=False, labels=DECADES)
    region = {k: v["grp"] for k, v in json.loads((HERE / "data" / "eez_region.json").read_text(encoding="utf-8")).items()}

    rows = []
    for decade, sub in yearly.groupby("decade", observed=True):
        flows = sub.groupby(["focal_system_id", "partner", "coupling_type"], as_index=False)["flow_value"].sum()
        ind = summarize_metacoupling(flows, system_col="focal_system_id", partner_col="partner",
                                     coupling_col="coupling_type", weight_col="flow_value", group_cols=None)
        ind["region"] = ind["focal_system_id"].map(region)
        ind = ind[ind["region"].notna()]
        for name, s in list(ind.groupby("region")) + [("All EEZs", ind)]:
            row = {"decade": decade, "region": name, "catch_MMT": s["F_total"].sum() / 1e6,
                   "TFS": s["F_T"].sum() / s["F_total"].sum()}
            for col in ("MFE", "TFCI", "ENP_T"):
                row[col] = step03.weighted_mean(s[col], s["F_total"])
            row["mean_n_T"] = step03.weighted_mean(s["n_T"].where(s["n_T"] > 0), s["F_total"])
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "decade_regional.csv", index=False)
    print(result.pivot(index="region", columns="decade", values="TFS").round(2).to_string())
    print("Wrote outputs/decade_regional.csv")


if __name__ == "__main__":
    main()
