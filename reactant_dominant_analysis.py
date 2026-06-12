"""
For each unique set of reactants within a filebase, test whether the set
of dominant products ever varies across CRNs that share those reactants.

Scientific question
-------------------
When we fix the network topology (filebase) and the choice of reactant
species, but vary the kinetic rate constants (different CRN records), does
the set of dominant products change?

  - If the dominant product set is always the same regardless of kinetics
    -> the dominant products are determined by topology alone.
  - If different kinetics can produce different dominant product sets
    -> kinetics influence which products dominate, not just topology.

This is tested only on high_yield_switchable CRNs (high_yield_switchable=True)
because those are the ones where dominance is chemically meaningful
(each dominant product achieves yield >= 0.5 somewhere).

For each (filebase, reactants) group the script reports:
  - How many distinct dominant-product sets appear across different CRNs
  - What those sets are
  - Whether the dominant set is fixed (topology-determined) or variable
    (kinetics-dependent)

Output CSV columns
------------------
    filebase            network identifier
    reactants           pipe-separated reactant species (the fixed choice)
    n_crns              number of high_yield_switchable CRNs with this
                        (filebase, reactants) combination
    n_distinct_dom_sets number of distinct dominant-product sets observed
                        across those CRNs
    topology_determined True if n_distinct_dom_sets == 1 (same dominant
                        products regardless of kinetics)
                        False if n_distinct_dom_sets > 1 (kinetics change
                        which products dominate)
    dominant_sets       semicolon-separated list of all distinct
                        dominant-product sets observed, each set
                        represented as pipe-separated species names
                        e.g. "s1|s4;s1|s9" means two distinct sets were
                        seen: {s1,s4} and {s1,s9}

Summary printed to terminal
----------------------------
  - Total (filebase, reactants) groups analysed
  - How many are topology-determined vs kinetics-dependent
  - Examples of kinetics-dependent groups

Usage
-----
    python reactant_dominant_analysis.py <switch_csv> <output_csv>

Arguments
---------
    switch_csv  : CSV from batch_switchability3.py
    output_csv  : output CSV with per-(filebase, reactants) summary
"""

import sys
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description='Test whether dominant products depend on kinetics or '
                    'topology for each (filebase, reactants) combination.'
    )
    parser.add_argument('switch_csv',  type=str,
                        help='CSV from batch_switchability3.py.')
    parser.add_argument('output_csv',  type=str,
                        help='Output CSV path.')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load and filter to high_yield_switchable CRNs
    # -------------------------------------------------------------------------
    df = pd.read_csv(args.switch_csv,
                     dtype={'dominant_species': str,
                            'reactants': str})
    print(f"Total rows loaded: {len(df)}", flush=True)

    # Coerce boolean — pd.read_csv may read 'True'/'False' as strings
    col = 'high_yield_switchable'
    if df[col].dtype == object:
        df[col] = df[col].map({'True': True, 'False': False,
                                True: True, False: False})

    df = df[df[col] == True].copy()
    print(f"high_yield_switchable rows: {len(df)}", flush=True)

    if len(df) == 0:
        print("No high_yield_switchable CRNs found.", flush=True)
        pd.DataFrame(columns=[
            'filebase', 'reactants', 'n_crns',
            'n_distinct_dom_sets', 'topology_determined', 'dominant_sets'
        ]).to_csv(args.output_csv, index=False)
        return

    # -------------------------------------------------------------------------
    # Normalise the reactants and dominant_species fields.
    #
    # Both fields may use '|' (from batch_switchability3.py) or ',' as
    # separator depending on which version wrote the file.
    # We normalise to a frozenset of species names so that ordering within
    # the field does not affect the comparison.
    #
    # reactants:        identifies which species were the initial inputs
    # dominant_species: the set of species that were ever dominant across
    #                   different initial concentration conditions for this CRN
    # -------------------------------------------------------------------------

    def parse_species_field(val):
        """
        Parse a pipe- or comma-separated species string into a frozenset.
        Returns frozenset() for NaN or empty strings.
        """
        if pd.isna(val) or str(val).strip() == '':
            return frozenset()
        # Try pipe first (batch_switchability3.py convention), then comma
        s = str(val).strip()
        if '|' in s:
            return frozenset(x.strip() for x in s.split('|') if x.strip())
        else:
            return frozenset(x.strip() for x in s.split(',') if x.strip())

    def frozenset_to_str(fs):
        """Canonical pipe-separated string for a frozenset of species."""
        return '|'.join(sorted(fs))

    df['reactants_set']   = df['reactants'].apply(parse_species_field)
    df['dom_set']         = df['dominant_species'].apply(parse_species_field)

    # Drop rows where parsing produced empty sets (malformed data)
    n_before = len(df)
    df = df[df['reactants_set'].apply(len) > 0].copy()
    df = df[df['dom_set'].apply(len) > 0].copy()
    if len(df) < n_before:
        print(f"Dropped {n_before - len(df)} rows with empty "
              f"reactants or dominant_species.", flush=True)

    # -------------------------------------------------------------------------
    # For each (filebase, reactants_set) group, collect all distinct
    # dominant-product sets seen across different CRNs.
    #
    # Each CRN record with the same filebase and same reactants represents
    # a different choice of kinetic rate constants.  If the dominant_species
    # set varies across these records, kinetics influence which products
    # dominate.
    # -------------------------------------------------------------------------
    output_rows = []

    # Group by (filebase, reactants_set).
    # Since frozensets are not directly hashable in pandas groupby, we use
    # a canonical string representation as the groupby key, then recover
    # the original set from the first row of each group.
    df['reactants_key'] = df['reactants_set'].apply(frozenset_to_str)

    for (filebase, reactants_key), group in df.groupby(
            ['filebase', 'reactants_key']):

        # All distinct dominant-product sets observed for this
        # (filebase, reactants) combination
        distinct_dom_sets = group['dom_set'].unique()
        # unique() on object dtype returns array of frozensets
        n_distinct = len(distinct_dom_sets)

        # topology_determined: only one distinct dominant-product set was
        # ever seen, regardless of which kinetic constants were used.
        # This means the topology alone determines which products dominate.
        topology_determined = (n_distinct == 1)

        # Serialise the distinct sets for the output CSV:
        # each set as pipe-separated species, sets separated by semicolons
        dom_sets_str = ';'.join(
            frozenset_to_str(ds) for ds in distinct_dom_sets
        )

        output_rows.append({
            'filebase'            : filebase,
            'reactants'           : reactants_key,
            'n_crns'              : len(group),
            'n_distinct_dom_sets' : n_distinct,
            'topology_determined' : topology_determined,
            'dominant_sets'       : dom_sets_str,
        })

    out_df = pd.DataFrame(output_rows)
    out_df.sort_values(['filebase', 'reactants'], inplace=True)
    out_df.reset_index(drop=True, inplace=True)

    # -------------------------------------------------------------------------
    # Write output
    # -------------------------------------------------------------------------
    col_order = [
        'filebase', 'reactants', 'n_crns',
        'n_distinct_dom_sets', 'topology_determined', 'dominant_sets',
    ]
    out_df[col_order].to_csv(args.output_csv, index=False)

    # -------------------------------------------------------------------------
    # Terminal summary
    # -------------------------------------------------------------------------
    n_groups      = len(out_df)
    n_topo        = int(out_df['topology_determined'].sum())
    n_kinetics    = n_groups - n_topo

    print(f"\nTotal (filebase, reactants) groups analysed: {n_groups}",
          flush=True)
    print(f"Topology-determined (same dominant products for all kinetics): "
          f"{n_topo}  ({100*n_topo/n_groups:.1f}%)", flush=True)
    print(f"Kinetics-dependent  (different dominant products possible):    "
          f"{n_kinetics}  ({100*n_kinetics/n_groups:.1f}%)", flush=True)

    if n_kinetics > 0:
        print(f"\nExamples of kinetics-dependent groups "
              f"(up to 5):", flush=True)
        examples = out_df[~out_df['topology_determined']].head(5)
        for _, row in examples.iterrows():
            print(f"  filebase={row['filebase']}  "
                  f"reactants=[{row['reactants']}]  "
                  f"n_crns={row['n_crns']}  "
                  f"n_distinct_dom_sets={row['n_distinct_dom_sets']}",
                  flush=True)
            # Print each distinct dominant set on its own line
            for ds_str in row['dominant_sets'].split(';'):
                print(f"    dominant set: [{ds_str}]", flush=True)

    print(f"\nOutput written to {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
