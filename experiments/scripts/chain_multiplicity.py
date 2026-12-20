"""Paths through a background intermediate account: in-degree times out-degree, counted in transactions.

For one data set (labeling S, the graph of the chain input: self-transactions left out, and for AMLGentex the rows of
the income source and the spending sink left out), reads the accounts that are intermediate in some open chain of
length m without conservation (I_inf(m), from a conservation-effect record), keeps the background ones (no laundering
transaction), and reports for them the distribution of (incoming transactions) x (outgoing transactions) in the whole
graph. That product is the number of length-2 paths that use the account as their middle account, not the number of
chains of length m through it.

The graph is rebuilt with the loader the export uses. Before any number is reported, the number of accounts, of
transactions and of laundering accounts must equal the export: the .tg file and its export record when they are on
this machine, the export record named with --export-record otherwise (the Large sets, exported on the measurement
machine).

Run: python experiments/scripts/chain_multiplicity.py --source amlworld --dataset HI-Small \\
         --effect-record 20261017T135405 [--export-record 20261013T204909] [--length 5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "probes"))

from round2_measurements import load  # noqa: E402

CHAIN = ROOT / "datasets" / "chain"
INV = ROOT / "results-invariant"
OUT = Path(os.environ["RUN_RECORD_DIR"]) if os.environ.get("RUN_RECORD_DIR") else ROOT / "experiments" / "results"


def export_info(dataset: str, export_record: str | None) -> dict:
    local = CHAIN / f"{dataset}_S.json"
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    if export_record is None:
        sys.exit(f"{local.name} is not on this machine: name the chain-input record of {dataset} with --export-record")
    text = (INV / "chain-input" / export_record / "stdout.txt").read_text(encoding="utf-8")
    info = json.loads(text[text.index("{"): text.index("}") + 1])
    if info.get("dataset") != dataset or info.get("labeling") != "S":
        sys.exit(f"chain-input/{export_record} is not the export of {dataset}, labeling S")
    return info


def intermediates(record: str, length: int) -> set:
    rec = INV / "chain-conservation-effect" / record
    path = next((rec / n for n in ("accounts_theta_inf.tsv.gz", "accounts_theta_inf.tsv") if (rec / n).is_file()), None)
    if path is None:
        sys.exit(f"{record}: no accounts_theta_inf.tsv(.gz)")
    r = pd.read_csv(path, sep="\t")
    r = r[(r["kind"] == "open") & (r["role"] == "intermediate") & (r["length"] == length)]
    return set(r["account"].tolist())


def multiplicity(edges: pd.DataFrame, accounts: set, marked: set) -> tuple[np.ndarray, int]:
    indeg = edges.groupby("dst").size()
    outdeg = edges.groupby("src").size()
    background = sorted(accounts - marked)
    ins = indeg.reindex(background).to_numpy()
    outs = outdeg.reindex(background).to_numpy()
    if np.isnan(ins).any() or np.isnan(outs).any():
        sys.exit("an intermediate account has no incoming or no outgoing transaction in the graph")
    return ins.astype(np.int64) * outs.astype(np.int64), len(accounts & marked)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["amlworld", "amlgentex"], required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--effect-record", required=True, help="chain-conservation-effect run of this data set, labeling S")
    ap.add_argument("--export-record", help="chain-input run of this data set, labeling S (when the .tg is not here)")
    ap.add_argument("--length", type=int, default=5)
    args = ap.parse_args()

    meta = json.loads((INV / "chain-conservation-effect" / args.effect_record / "run_meta.json").read_text())
    cmd = " ".join(meta["command"])
    if f"--dataset {args.dataset} " not in cmd + " " or "--labeling S" not in cmd or meta["exit_code"] != 0:
        sys.exit(f"{args.effect_record}: not a finished conservation-effect run of {args.dataset}, labeling S")
    info = export_info(args.dataset, args.export_record)

    edges, _, _ = load(args.source, args.dataset)
    flagged = edges["laundering"].to_numpy() == 1
    laundering = np.union1d(edges["src"].to_numpy()[flagged], edges["dst"].to_numpy()[flagged])
    edges = edges.loc[edges["src"].to_numpy() != edges["dst"].to_numpy(), ["src", "dst"]]
    ids = np.union1d(edges["src"].to_numpy(), edges["dst"].to_numpy())
    marked = set(np.intersect1d(laundering, ids).tolist())
    got = {"accounts": len(ids), "transactions": len(edges), "laundering_accounts": len(marked)}
    want = {k: int(info[k]) for k in got}
    if got != want:
        sys.exit(f"the rebuilt graph differs from the export: {got} here, {want} in the export")
    print(f"graph agrees with the export: {got}")

    inter = intermediates(args.effect_record, args.length)
    if not inter:
        sys.exit(f"I_inf({args.length}) is empty in {args.effect_record}")
    prod, laundering_inter = multiplicity(edges, inter, marked)
    q = np.percentile(prod, [25, 50, 75])
    row = {"dataset": args.dataset, "length": args.length, "intermediates": len(inter),
           "laundering_intermediates": laundering_inter, "background_intermediates": len(prod),
           "median": float(np.median(prod)), "mean": float(prod.mean()), "min": int(prod.min()),
           "p25": float(q[0]), "p75": float(q[2]), "max": int(prod.max()),
           "share_at_least_10": float((prod >= 10).mean())}
    pd.DataFrame([row]).to_csv(OUT / "multiplicity.csv", index=False)
    for k, v in row.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
