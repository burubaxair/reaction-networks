"""
Find CRNs that contain dead substrates.

A substrate (initial reactant) is DEAD if it takes part in no reaction that can
ever fire, starting from that CRN's substrate set and rate constants.

Usage
-----
    python find_dead_substrates.py <gml_dir> <parquet_dir> [--out FILE]

Output defaults to dead_substrates_<parquet_dir name>.csv

Expects <network>.gml and <network>_crns.parquet (optionally <network>_meta.parquet).
"""
import argparse
import io
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def load_array(blob):
    """Decode an array saved with np.savez_compressed(arr=...)."""
    return np.load(io.BytesIO(blob), allow_pickle=False)["arr"]


def load_network(gml_path):
    """Return species, reactions and {reaction: {species: coefficient}}."""
    G = nx.read_gml(gml_path)
    species = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "species"]
    reactions = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "reactions"]
    stoich = {r: {s: int(G[r][s]["stoich_coeff"]) for s in G.neighbors(r)}
              for r in reactions}
    return species, reactions, stoich


def expand_network(substrates, reactions, stoich, kf, kb):
    """
    Grow the set of available species until nothing new can happen.

    Forward  (needs kf > 0): all species with coefficient < 0 must be available.
    Backward (needs kb > 0): all species with coefficient > 0 must be available.

    Returns (available species, reactions that can fire in some direction).
    """
    available = set(substrates)
    active = set()
    changed = True
    while changed:
        changed = False
        for j, r in enumerate(reactions):
            left = {s for s, c in stoich[r].items() if c < 0}
            right = {s for s, c in stoich[r].items() if c > 0}
            for k, needed, made in ((kf[j], left, right), (kb[j], right, left)):
                if k > 0 and needed <= available:
                    if r not in active or not made <= available:
                        changed = True
                    active.add(r)
                    available |= made
    return available, active


def dead_substrates(substrates, reactions, stoich, kf, kb):
    """Substrates that appear in no active reaction."""
    _, active = expand_network(substrates, reactions, stoich, kf, kb)
    used = {s for r in active for s in stoich[r]}
    return [s for s in substrates if s not in used], [r for r in reactions if r in active]


def max_change(final_conc, grid, axis, species_column):
    """Largest |final - initial| of one substrate over the whole grid."""
    shape = [1] * (final_conc.ndim - 1)
    shape[axis] = len(grid)
    diff = np.abs(final_conc[..., species_column] - grid.reshape(shape))
    return np.nan if np.isnan(diff).all() else float(np.nanmax(diff))


def check_file(crns_path, gml_path):
    """Return (number of CRNs checked, list of records with dead substrates)."""
    species, reactions, stoich = load_network(gml_path)
    grid = np.linspace(0.1, 0.9, 5)  # generator default

    meta_path = crns_path.with_name(crns_path.name.replace("_crns", "_meta"))
    if meta_path.exists():
        meta = pd.read_parquet(meta_path).iloc[0]
        species, reactions = list(meta["species"]), list(meta["reactions"])
        grid = load_array(meta["conc_grid"])

    df = pd.read_parquet(crns_path)
    cache, found = {}, []
    for row_no, row in enumerate(df.itertuples(index=False)):
        subs = list(row.reactants)
        kf, kb = load_array(row.kf), load_array(row.kb)

        # Only WHICH constants are zero matters, so results can be reused.
        key = (tuple(subs), tuple(kf > 0), tuple(kb > 0))
        if key not in cache:
            cache[key] = dead_substrates(subs, reactions, stoich, kf, kb)
        dead, active = cache[key]
        if not dead:
            continue

        # Independent check against the simulation: a dead substrate must not change.
        final = load_array(row.final_conc)
        change = max(max_change(final, grid, subs.index(s), species.index(s))
                     for s in dead)

        found.append({
            "network": crns_path.name.replace("_crns.parquet", ""),
            "row": row_no,
            "substrates": ";".join(subs),
            "dead_substrates": ";".join(dead),
            "n_dead": len(dead),
            "active_reactions": ";".join(active),
            "kf": ";".join(f"{v:.8g}" for v in kf),
            "kb": ";".join(f"{v:.8g}" for v in kb),
            "max_change_of_dead": change,
        })
    return len(df), found


def main():
    ap = argparse.ArgumentParser(description="Find CRNs with dead substrates.")
    ap.add_argument("gml_dir", type=Path, help="folder with .gml files")
    ap.add_argument("data_dir", type=Path, help="folder with parquet files")
    ap.add_argument("--out", type=Path, help="output CSV")
    args = ap.parse_args()
    for folder in (args.gml_dir, args.data_dir):
        if not folder.is_dir():
            ap.error(f"not a folder: {folder}")
    folder = args.data_dir.resolve()
    out = args.out or Path(f"dead_substrates_{folder.name}.csv")

    gml = {p.stem: p for p in args.gml_dir.rglob("*.gml")}
    records, problems = [], []
    files = sorted(folder.rglob("*_crns.parquet"))
    n_crns = n_files = 0
    for path in files:
        name = path.name.replace("_crns.parquet", "")
        if name not in gml:
            problems.append(f"{path}: no matching GML file")
            continue
        try:
            checked, found = check_file(path, gml[name])
        except Exception as exc:  # report and carry on with the other files
            problems.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        n_files += 1
        n_crns += checked
        records += [{"folder": folder.name, **rec} for rec in found]

    columns = ["folder", "network", "row", "substrates", "dead_substrates", "n_dead",
               "active_reactions", "kf", "kb", "max_change_of_dead"]
    pd.DataFrame(records, columns=columns).to_csv(out, index=False)

    print(f"{folder.name}: {n_files}/{len(files)} files checked, {n_crns} CRNs, "
          f"{len(records)} with dead substrates")
    suspicious = [r for r in records if r["max_change_of_dead"] > 1e-3]  # above solver noise
    if suspicious:
        print(f"WARNING: {len(suspicious)} flagged substrates changed concentration")
    for p in problems:
        print("PROBLEM:", p, file=sys.stderr)
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
