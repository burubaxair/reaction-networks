"""
Remove CRNs with dead substrates from a switch CSV.

Usage
-----
    python remove_dead_crns.py conc2r_switch.csv dead_substrates_conc2r.csv
    python remove_dead_crns.py SWITCH DEAD --out OUT.csv --index-base 1

A CRN is identified by network (filebase) and row number (crn_index).
The reactants are compared as a safety check.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd


def network_name(value):
    """'path/NET_crns.parquet', 'NET_ylds' and 'NET' all become 'NET'."""
    name = re.split(r"[\\/]", value.strip())[-1]
    name = re.sub(r"\.(parquet|gml|csv)$", "", name)
    return re.sub(r"_(crns|ylds|yields|meta)$", "", name)


def species_set(value):
    """Read 's1;s9', 's1,s9' or "['s1' 's9']" as the same set."""
    return frozenset(re.findall(r"[A-Za-z_]\w*", value))


def read_csv(path, needed):
    # Read everything as text so the output keeps the values exactly as they were.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {path} has no column(s): {', '.join(missing)}")
    return df


def main():
    ap = argparse.ArgumentParser(description="Remove CRNs with dead substrates.")
    ap.add_argument("switch_csv", type=Path)
    ap.add_argument("dead_csv", type=Path)
    ap.add_argument("--out", type=Path, help="default: <switch name>_no_dead.csv")
    ap.add_argument("--index-base", type=int, choices=[0, 1], default=0,
                    help="number of the first row in crn_index (default 0)")
    args = ap.parse_args()
    out = args.out or args.switch_csv.with_name(args.switch_csv.stem + "_no_dead.csv")
    if out.resolve() in (args.switch_csv.resolve(), args.dead_csv.resolve()):
        sys.exit("ERROR: the output file must differ from the input files")

    switch = read_csv(args.switch_csv, ["filebase", "crn_index", "reactants"])
    dead = read_csv(args.dead_csv, ["network", "row", "substrates"])

    # (network, row) -> substrates, for every CRN with a dead substrate
    dead_rows = {(network_name(n), int(r)): species_set(s)
                 for n, r, s in zip(dead.network, dead.row, dead.substrates)}
    dead_pairs = {(net, subs) for (net, _), subs in dead_rows.items()}

    keys, remove, mismatched, suspect = [], [], [], []
    for line, (filebase, index, reactants) in enumerate(
            zip(switch.filebase, switch.crn_index, switch.reactants), start=2):
        net, row = network_name(filebase), int(float(index)) - args.index_base
        subs = species_set(reactants)
        keys.append((net, row))
        is_dead = (net, row) in dead_rows
        remove.append(is_dead)
        if is_dead and dead_rows[(net, row)] != subs:
            mismatched.append(line)
        elif not is_dead and (net, subs) in dead_pairs:
            suspect.append(line)

    if mismatched:
        sys.exit(f"ERROR: reactants disagree on {len(mismatched)} lines (first: "
                 f"{mismatched[:5]}). crn_index may not be the parquet row number, "
                 "or the two files do not belong together. Nothing was written.")

    kept = switch[[not r for r in remove]]
    kept.to_csv(out, index=False)

    original = len(set(keys))
    left = len({k for k, r in zip(keys, remove) if not r})
    print(f"Original CRNs:         {original}")
    print(f"Removed (dead):        {original - left}")
    print(f"CRNs left in output:   {left}")
    if len(switch) != original:
        print(f"Rows in file:          {len(switch)} before, {len(kept)} after")
    print(f"Written: {out}")

    if dead_rows and original == left:
        print("WARNING: nothing was removed. Check filebase and crn_index.")
    if suspect:
        print(f"WARNING: {len(suspect)} kept lines have the same network and reactants "
              f"as a dead CRN (first: {suspect[:5]}). This is expected only if rate "
              "constants are zero; otherwise check crn_index and --index-base.")


if __name__ == "__main__":
    main()
