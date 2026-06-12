#!/usr/bin/env python3
import csv
import argparse
import numpy as np
from collections import defaultdict
import json


def safe_float_list(field):
    if field is None:
        return []
    field = field.strip().strip('"')
    if field == "":
        return []
    out = []
    for x in field.split(","):
        x = x.strip()
        if x == "" or x.lower() == "nan":
            continue
        try:
            out.append(float(x))
        except ValueError:
            return None
    return out


def safe_float(x):
    try:
        if x is None:
            return None
        x = x.strip()
        if x == "" or x.lower() == "nan":
            return None
        return float(x)
    except:
        return None


def load_bad_keys(path):
    bad = set()
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fb = row.get("filebase")
            idx = row.get("crn_index")
            if fb is not None and idx is not None:
                bad.add((fb, idx))
    return bad


def compute_switch_degree_hy(matrix_str, hy_indices):
    """
    matrix_str: "r00,r01; r10,r11; ..."
    hy_indices: list of indices to keep
    """
    if matrix_str is None:
        return None

    matrix_str = matrix_str.strip().strip('"')
    if matrix_str == "" or matrix_str.lower() == "nan":
        return None

    try:
        # parse matrix
        rows = [r.strip() for r in matrix_str.split(";") if r.strip()]
        mat = [list(map(float, r.split(","))) for r in rows]

        n = len(mat)
        if any(len(row) != n for row in mat):
            return None  # malformed

        # subset matrix
        sub = [[mat[i][j] for j in hy_indices] for i in hy_indices]
        k = len(sub)

        if k < 2:
            return None  # no off-diagonal

        # collect off-diagonal elements
        vals = []
        for i in range(k):
            for j in range(k):
                if i != j:
                    v = sub[i][j]
                    if v <= 0:
                        return None  # invalid for log
                    vals.append(v)

        if not vals:
            return None

        return float(np.exp(np.mean(np.log(vals))))

    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--bad_rows", required=True)
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    bad_keys = load_bad_keys(args.bad_rows)

    total_crn = 0
    switchable_crn = 0
    k_counts = defaultdict(int)

    filebase_has_switchable = {}

    yield_by_k = defaultdict(list)
    switchdeg_all = []
    switchdeg_by_k = defaultdict(list)

    # --- streaming writers for k-specific CSVs ---
    writers = {}
    files = {}

    with open(args.input, newline='') as f:
        reader = csv.DictReader(f)

        # add new column to output
        fieldnames = reader.fieldnames + ["switch_degree_hy"]

        for row in reader:
            key = (row.get("filebase"), row.get("crn_index"))

            # skip bad rows
            if key in bad_keys:
                continue

            yields = safe_float_list(row.get("max_yields"))
            if yields is None or len(yields) == 0:
                continue

            # HY filter
            hy_indices = [i for i, y in enumerate(yields) if y >= 0.5]
            if len(hy_indices) == 0:
                continue

            k = len(hy_indices)
            total_crn += 1
            k_counts[k] += 1

            is_switchable = (k >= 2)
            if is_switchable:
                switchable_crn += 1

            filebase = row["filebase"]

            if filebase not in filebase_has_switchable:
                filebase_has_switchable[filebase] = False
            if is_switchable:
                filebase_has_switchable[filebase] = True

            # --- compute switch_degree_hy ---
            sd_hy = compute_switch_degree_hy(
                row.get("switch_matrix"),
                hy_indices
            )

            # --- save rows per k (only valid switchable with sd_hy) ---
            if is_switchable and sd_hy is not None:

                if k not in writers:
                    out_path = f"{args.out_prefix}_hy_switchable_k{k}.csv"
                    fout = open(out_path, "w", newline='')
                    writer = csv.DictWriter(fout, fieldnames=fieldnames)
                    writer.writeheader()
                    writers[k] = writer
                    files[k] = fout

                row_out = dict(row)
                row_out["switch_degree_hy"] = sd_hy

                writers[k].writerow(row_out)

                # store for histograms
                switchdeg_all.append(sd_hy)
                switchdeg_by_k[k].append(sd_hy)

            # best_max_yield (independent of sd_hy)
            y_best = safe_float(row["best_max_yield"])
            if y_best is not None:
                yield_by_k[k].append(y_best)



    # close all open files
    for f in files.values():
        f.close()

    # --- summary ---
    n_filebase_no_switch = sum(
        1 for v in filebase_has_switchable.values() if not v
    )

    k_counts_dict = {str(k): int(v) for k, v in k_counts.items()}
    k_fraction_dict = {
        str(k): (v / total_crn if total_crn else None)
        for k, v in k_counts.items()
    }

    summary = {
        "total_crn_hy": total_crn,
        "switchable_crn_hy": switchable_crn,
        "fraction_switchable_hy": switchable_crn / total_crn if total_crn else None,
        "n_filebase_total_hy": len(filebase_has_switchable),
        "n_filebase_no_switchable_hy": n_filebase_no_switch,
        "k_counts_hy": k_counts_dict,
        "k_fraction_hy": k_fraction_dict
    }

    with open(args.out_prefix + "_hy_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # --- save histogram data ---
    for k, arr in yield_by_k.items():
        np.savez_compressed(
            f"{args.out_prefix}_hy_yield_k{k}.npz",
            data=np.array(arr)
        )

    np.savez_compressed(
        f"{args.out_prefix}_hy_switchdeg_all.npz",
        data=np.array(switchdeg_all)
    )

    for k, arr in switchdeg_by_k.items():
        np.savez_compressed(
            f"{args.out_prefix}_hy_switchdeg_k{k}.npz",
            data=np.array(arr)
        )


if __name__ == "__main__":
    main()