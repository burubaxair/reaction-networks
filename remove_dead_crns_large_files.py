"""
Remove CRNs with dead substrates from a switch CSV (works on very large files).

Usage
-----
    python remove_dead_crns.py conc2r_switch.csv dead_substrates_conc2r.csv
    python remove_dead_crns.py SWITCH DEAD --out OUT.csv --index-base 1

Files are read one line at a time, so memory use does not grow with line length
or with the size of the switch file (only 1 byte per CRN is remembered).
A CRN is identified by network (filebase) and row number (crn_index).
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

csv.field_size_limit(2**31 - 1)  # allow very long fields, e.g. switch_matrix


def network_name(value):
    """'path/NET_crns.parquet', 'NET_ylds' and 'NET' all become 'NET'."""
    name = re.split(r"[\\/]", value.strip())[-1]
    name = re.sub(r"\.(parquet|gml|csv)$", "", name)
    return re.sub(r"_(crns|ylds|yields|meta)$", "", name)


def species_set(value):
    """Read 's1;s9', 's1|s9' or "['s1' 's9']" as the same set."""
    return frozenset(re.findall(r"[A-Za-z_]\w*", value))


def open_csv(path):
    return open(path, newline="", encoding="utf-8-sig")


def column_numbers(header, needed, path):
    missing = [c for c in needed if c not in header]
    if missing:
        sys.exit(f"ERROR: {path} has no column(s): {', '.join(missing)}")
    return [header.index(c) for c in needed]


def load_dead(path):
    """Keep only what is needed from the dead-substrate file."""
    dead_rows = {}    # (network, row) -> substrates
    dead_pairs = {}   # (network, substrates) -> dead CRNs with NO zero rate constant
    shared = {}       # store each distinct substrate set only once
    with open_csv(path) as f:
        reader = csv.reader(f)
        header = next(reader, [])
        i_net, i_row, i_sub, i_kf, i_kb = column_numbers(
            header, ["network", "row", "substrates", "kf", "kb"], path)
        for line in reader:
            if not line:
                continue
            net = sys.intern(network_name(line[i_net]))
            subs = species_set(line[i_sub])
            subs = shared.setdefault(subs, subs)
            dead_rows[(net, int(line[i_row]))] = subs
            has_zero = any(float(k) == 0 for k in f"{line[i_kf]};{line[i_kb]}".split(";"))
            dead_pairs[(net, subs)] = dead_pairs.get((net, subs), 0) + (not has_zero)
    return dead_rows, dead_pairs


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
    partial = out.with_name(out.name + ".partial")  # renamed only if all goes well

    dead_rows, dead_pairs = load_dead(args.dead_csv)

    seen = {}              # network -> bytearray, one byte per CRN row number
    suspect_pairs = set()  # dead (network, substrates) that also have kept lines
    lines = kept_lines = original = removed = suspects = mismatches = 0
    first_suspect, first_mismatch = [], []

    with open_csv(args.switch_csv) as src, \
            open(partial, "w", newline="", encoding="utf-8") as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst, lineterminator="\n")
        header = next(reader, [])
        i_net, i_row, i_sub = column_numbers(
            header, ["filebase", "crn_index", "reactants"], args.switch_csv)
        writer.writerow(header)

        for fields in reader:
            if not fields:
                continue
            lines += 1
            net = sys.intern(network_name(fields[i_net]))
            row = int(float(fields[i_row])) - args.index_base
            if row < 0:
                sys.exit("ERROR: crn_index 0 found, so do not use --index-base 1")
            subs = species_set(fields[i_sub])

            flags = seen.setdefault(net, bytearray())
            if row >= len(flags):
                flags.extend(bytes(row + 1 - len(flags)))
            new = not flags[row]
            flags[row] = 1
            original += new

            dead_subs = dead_rows.get((net, row))
            if dead_subs is not None:
                removed += new
                if dead_subs != subs:
                    mismatches += 1
                    if len(first_mismatch) < 5:
                        first_mismatch.append(reader.line_num)
                continue

            if (net, subs) in dead_pairs:
                suspects += 1
                suspect_pairs.add((net, subs))
                if len(first_suspect) < 5:
                    first_suspect.append(reader.line_num)
            writer.writerow(fields)
            kept_lines += 1

    if mismatches:
        partial.unlink()
        sys.exit(f"ERROR: reactants disagree on {mismatches} lines (first: "
                 f"{first_mismatch}). crn_index may not be the parquet row number, "
                 "or the two files do not belong together. Nothing was written.")
    os.replace(partial, out)

    print(f"Original CRNs:         {original}")
    print(f"Removed (dead):        {removed}")
    print(f"CRNs left in output:   {original - removed}")
    if lines != original:
        print(f"Rows in file:          {lines} before, {kept_lines} after")
    print(f"Written: {out}")

    if dead_rows and not removed:
        print("WARNING: nothing was removed. Check filebase and crn_index.")
    if suspects:
        unexplained = sum(dead_pairs[p] for p in suspect_pairs)
        print(f"Note: {suspects} kept lines share network and reactants with a "
              f"removed CRN (first: {first_suspect}).")
        if unexplained:
            print(f"WARNING: {unexplained} of those dead CRNs have no zero rate "
                  "constant. Check crn_index and --index-base.")
        else:
            print("This is fine: all of those dead CRNs have a zero rate constant.")


if __name__ == "__main__":
    main()
