"""What conservation changes in the mined chains: laundering accounts among their intermediate accounts.

For one data set and one labeling, mines the open chains of the chain input twice with the same
threshold and maximum length, once with conservation (theta = 0.2) and once without (theta = inf),
marking the accounts that have at least one laundering transaction. Closed chains are left out of
both runs: without conservation, deciding whether an account closes a cycle of a given length is a
cycle search over the whole graph, and the measures below concern open chains only. For every open-chain length m >= 2:

  I(m)  accounts at an intermediate position of some reported open chain of length m
  P(m)  share of I(m) that is marked (laundering accounts)
  R(m)  share of the planted-chain intermediate accounts of length m (C(m)) that lie in I(m)
  OR(m) odds of P(m) with conservation divided by the odds without

Writes the two pattern tables, the two account-role tables and conservation_effect.csv into the run
record, and prints the values the hypotheses are decided on.

With --shuffle-amounts SEED the amounts are permuted at random among all transactions of the chain input
(sources, targets and labels unchanged) before mining, in a copy on local disk: the null in which amounts
carry no information tied to the structure. --shuffle-within narrows the permutation to the transactions of one
source account, of one target account, or to the background transactions (laundering transactions keep their
amounts; the laundering flag of every line is taken from the data loader, which must agree with the chain input
line by line on source, target and amount). With --inf-roles RUN_ID the theta = inf account roles are taken
from that earlier record instead of being mined again (without conservation, amounts are not read at all).

Run: python experiments/scripts/chain_conservation_effect.py --source amlworld --dataset HI-Small --labeling A
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "probes"))

from inchusm_aml.eval import planted_chains as pc  # noqa: E402
from round2_measurements import load  # noqa: E402

JAR = ROOT / "inchusm-miner" / "target" / "inchusm-miner-0.1.0-SNAPSHOT.jar"
CHAIN = ROOT / "datasets" / "chain"
OUT = Path(os.environ["RUN_RECORD_DIR"]) if os.environ.get("RUN_RECORD_DIR") else ROOT / "experiments" / "results"
THETAS = ("0.2", "inf")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def odds(p: float) -> float:
    return p / (1 - p) if p < 1 else math.inf


def effect_table(roles: dict, marked: set, planted_mid: dict, max_length: int) -> pd.DataFrame:
    """One row per open-chain length: |I|, marked accounts in I, P and R for each theta, and OR."""
    rows = []
    for m in range(2, max_length + 1):
        row = {"length": m, "planted_intermediates": len(planted_mid.get(m, ()))}
        for theta in THETAS:
            inter = set(roles[theta].loc[roles[theta]["length"] == m, "account"].tolist())
            hit = len(inter & marked)
            row[f"I_{theta}"] = len(inter)
            row[f"marked_{theta}"] = hit
            row[f"P_{theta}"] = hit / len(inter) if inter else float("nan")
            c = planted_mid.get(m, set())
            row[f"R_{theta}"] = len(inter & c) / len(c) if c else float("nan")
        p1, p0 = row["P_0.2"], row["P_inf"]
        row["OR"] = odds(p1) / odds(p0) if row["I_0.2"] and row["I_inf"] and 0 < p0 < 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def mine(graph: Path, marked: Path, theta: str, tau: int, length: int, heap: str) -> tuple[Path, Path]:
    patterns = OUT / f"patterns_theta_{theta}.tsv"
    roles = OUT / f"accounts_theta_{theta}.tsv"
    cmd = ["java", f"-Xmx{heap}", "-cp", str(JAR), "edu.huflit.inchusm.chain.ChainMain", "--graph", str(graph),
           "--theta", theta, "--min-support", str(tau), "--max-length", str(length), "--mark", str(marked),
           "--no-closed", "--out", str(patterns), "--accounts-out", str(roles)]
    print(f"\n[miner, theta={theta}]", flush=True)
    subprocess.run(cmd, check=True)
    return patterns, roles


def group_permutation(keys: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """An index array order with keys[order] == keys and order random within every group of equal keys."""
    by_key = np.argsort(keys, kind="stable")
    by_key_random = np.lexsort((rng.random(len(keys)), keys))
    order = np.empty(len(keys), dtype=np.int64)
    order[by_key] = by_key_random
    return order


def shuffled_copy(graph: Path, seed: int, dest: Path, within: str = "all", expected=None) -> Path:
    """The chain input with its transaction amounts permuted at random among all transactions (within = all), among
    the transactions of the same source account (source), of the same target account (target), or among the
    transactions not flagged as laundering (background); every other byte of every line is kept.

    For background, expected = (src, dst, amount, laundering) arrays in the order of the transaction lines; the copy
    is refused unless source, target and amount agree with the chain input on every line."""
    frame = pd.read_csv(graph, sep=" ", header=None, comment="#", names=["kind", "a", "b", "c", "amount"],
                        dtype={"kind": "category", "a": np.float64, "b": np.float64, "c": np.float64,
                               "amount": np.float64}, engine="c")
    tx = frame.loc[frame["kind"] == "e"]
    amounts = tx["amount"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    if within == "all":
        order = rng.permutation(len(amounts))
    elif within in ("source", "target"):
        order = group_permutation(tx["a" if within == "source" else "b"].to_numpy(dtype=np.int64), rng)
    elif within == "background":
        if expected is None:
            sys.exit("a background shuffle needs the laundering flag of every transaction line")
        src, dst, amt, laundering = (np.asarray(x) for x in expected)
        if not (len(src) == len(dst) == len(amt) == len(laundering) == len(amounts)):
            sys.exit(f"the loader gives {len(src)} transactions, the chain input {len(amounts)}")
        # amounts within 1e-12 relative: the C parser of pandas reads some 17-digit amounts one unit in the last place
        # away from the loader's value (measured: 6,766 of 1,037,081 lines of sweden_100K_easy, at most 2.3e-13)
        disagree = int(((tx["a"].to_numpy(dtype=np.int64) != src) | (tx["b"].to_numpy(dtype=np.int64) != dst)
                        | (np.abs(amounts - amt) > 1e-12 * np.abs(amt))).sum())
        if disagree:
            sys.exit(f"{disagree} transaction lines differ from the loader on source, target or amount")
        free = np.flatnonzero(~laundering.astype(bool))
        order = np.arange(len(amounts))
        order[free] = free[rng.permutation(len(free))]
        print(f"background shuffle: {len(free)} of {len(amounts)} transactions permuted, "
              f"{len(amounts) - len(free)} laundering transactions kept")
    else:
        sys.exit(f"unknown shuffle scope {within}")
    del frame, tx
    shuffled = amounts[order]
    out = dest / graph.name
    i = 0
    with open(graph, "r", encoding="utf-8") as src, open(out, "w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            if line.startswith("e "):
                head = line.rstrip("\n").rsplit(" ", 1)[0]
                dst.write(f"{head} {repr(float(shuffled[i]))}\n")
                i += 1
            else:
                dst.write(line)
    if i != len(amounts):
        sys.exit(f"shuffled {i} transaction lines, read {len(amounts)} amounts")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["amlworld", "amlgentex"], required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--labeling", choices=["S", "A"], required=True)
    ap.add_argument("--tau", type=int, default=10)
    ap.add_argument("--max-length", type=int, default=5)
    ap.add_argument("--heap", default="16g")
    ap.add_argument("--shuffle-amounts", type=int, metavar="SEED")
    ap.add_argument("--shuffle-within", choices=["all", "source", "target", "background"], default="all")
    ap.add_argument("--inf-roles", metavar="RUN_ID", help="reuse theta = inf account roles from this chain-conservation-effect record")
    args = ap.parse_args()

    graph = CHAIN / f"{args.dataset}_{args.labeling}.tg"
    marked_file = CHAIN / f"{args.dataset}_laundering_accounts.txt"
    info = json.loads((CHAIN / f"{args.dataset}_{args.labeling}.json").read_text(encoding="utf-8"))
    digest = sha256(graph)
    if digest != info["graph_sha256"]:
        sys.exit(f"{graph.name}: sha256 {digest} differs from the export record {info['graph_sha256']}; re-export it")
    print(f"input {graph.name} sha256 {digest} ({info['transactions']} transactions, {info['accounts']} accounts)")

    marked = set(np.loadtxt(marked_file, dtype=np.int64, ndmin=1).tolist())
    edges, ptx, _ = load(args.source, args.dataset)
    # the ground truth read here must name accounts exactly as the exported graph does
    e = edges[edges["src"] != edges["dst"]]
    flagged = edges["laundering"].to_numpy() == 1
    again = set(np.union1d(edges["src"].to_numpy()[flagged], edges["dst"].to_numpy()[flagged]).tolist())
    again &= set(np.union1d(e["src"].to_numpy(), e["dst"].to_numpy()).tolist())
    if again != marked:
        sys.exit(f"account ids differ between the export and this loader: {len(again ^ marked)} laundering accounts "
                 f"in one set only ({len(again)} here, {len(marked)} in {marked_file.name})")
    print(f"ground truth and export agree on all {len(marked)} laundering accounts")
    expected = None
    if args.shuffle_within == "background":
        keep = edges["src"].to_numpy() != edges["dst"].to_numpy()
        expected = (edges["src"].to_numpy(dtype=np.int64)[keep], edges["dst"].to_numpy(dtype=np.int64)[keep],
                    edges["amount"].to_numpy(dtype=np.float64)[keep], edges["laundering"].to_numpy()[keep] == 1)
    del edges, e
    planted = pc.planted_chains(ptx, args.max_length)
    planted = planted[planted["kind"] == "open"]
    planted_mid = {m: set(a for acc in g["accounts"] for a in acc[1:-1]) for m, g in planted.groupby("length")}

    scratch = tempfile.TemporaryDirectory(prefix="chain-shuffle-")
    if args.shuffle_amounts is not None:
        graph = shuffled_copy(graph, args.shuffle_amounts, Path(scratch.name), args.shuffle_within, expected)
        print(f"amounts permuted within {args.shuffle_within}, seed {args.shuffle_amounts}; shuffled input sha256 {sha256(graph)}")
    roles = {}
    for theta in THETAS:
        if theta == "inf" and args.inf_roles:
            record = ROOT / "results-invariant" / "chain-conservation-effect" / args.inf_roles
            # compressed once a record is committed, plain right after the run
            role_file = next((record / n for n in ("accounts_theta_inf.tsv.gz", "accounts_theta_inf.tsv") if (record / n).is_file()),
                             None)
            if role_file is None:
                sys.exit(f"{args.inf_roles}: no accounts_theta_inf.tsv(.gz) in that record")
            print(f"\n[theta=inf account roles reused from {args.inf_roles}]", flush=True)
        else:
            _, role_file = mine(graph, marked_file, theta, args.tau, args.max_length, args.heap)
        r = pd.read_csv(role_file, sep="\t")
        roles[theta] = r[(r["kind"] == "open") & (r["role"] == "intermediate")]
    scratch.cleanup()

    table = effect_table(roles, marked, planted_mid, args.max_length)
    table.insert(0, "labeling", args.labeling)
    table.insert(0, "dataset", args.dataset)
    table.to_csv(OUT / "conservation_effect.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n{args.dataset} labeling {args.labeling}: tau={args.tau}, max length {args.max_length}, "
          f"{len(marked)} marked accounts")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for m in (2, 3, 4):
        r = table[table["length"] == m].iloc[0]
        h11 = bool(r["OR"] >= 2) if not math.isnan(r["OR"]) else None
        h12 = (bool(r["R_0.2"] >= 0.5 * r["R_inf"]) if not (math.isnan(r["R_0.2"]) or math.isnan(r["R_inf"]))
               else None)
        print(f"  length {m}: H11 (OR >= 2): {h11}; H12 (R with conservation >= half of R without): {h12}"
              + ("" if r["planted_intermediates"] >= 30 else f"  [only {r['planted_intermediates']} planted "
                 "intermediate accounts: not counted]"))


if __name__ == "__main__":
    main()
