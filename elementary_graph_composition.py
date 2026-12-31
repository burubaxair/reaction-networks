"""
Decompose reaction-network GML files into the 15 elementary reaction graphs
(panels b-p of the figure), count how many of each type every network has, and
compute a large set of additional network descriptors that depend only on the
topology and stoichiometry stored in the GML (no kinetics, no reactant choice).

Why the decomposition is exact
------------------------------
A network GML is a bipartite graph: species nodes and reaction nodes, and every
edge joins one species to one reaction.  Each edge therefore belongs to exactly
one reaction node.  The "star" around a reaction node (the reaction plus the
signed stoichiometric coefficients on its edges) is what each panel of the
figure shows, so a network is the union of its reaction stars glued together at
shared species.  The count for panel k is the number of reaction nodes whose
star matches panel k.

Matching rule and orientation
-----------------------------
Species nodes in the figure are unlabelled, so a star is identified by the
multiset of signed coefficients on its edges, e.g. panel e = {-1, -1, +1}.

All reactions are reversible, so the direction in which a reaction is written
is arbitrary (A + B -> C is the same reaction as C -> A + B, all signs
flipped).  By default a reaction matches a panel if its multiset equals the
panel's OR its negation.  --orientation_sensitive requires an exact signed
match instead.

EVERY descriptor below is invariant under reversing any reaction, i.e. it does
not depend on which side the generator happened to write as "reactants".
(That is why no column counts "negative coefficients" or "pure product
species": such counts change when a reaction is written backwards.)  The
invariance is verified by a test that flips random reactions and compares rows.

Reactions matching none of the 15 panels are counted in n_other and listed in
other_signatures, so a mis-transcribed or incomplete panel table is visible.

Output columns
--------------
Identification and the 15 types
    filebase, n_species, n_reactions
    n_matched, n_other, n_types_present, types_present (b|e|g ...)
    n_b ... n_p                  number of reactions of each elementary type
    other_signatures             unmatched reactions as  sig:count  joined by '|'

A. Coefficient level (every edge of the bipartite graph carries one coefficient)
    n_edges                      number of species-reaction edges
    n_coef_abs1                  edges with |nu| = 1
    n_coef_abs2                  edges with |nu| = 2
    n_coef_abs3plus              edges with |nu| >= 3
    sum_abs_nu, max_abs_nu, mean_abs_nu
    n_nonunit_rxns               reactions having any |nu| >= 2

B. Reaction level
    n_dnu_zero_rxns              reactions with sum(nu) = 0 (molecule number conserved)
    n_dnu_abs1, n_dnu_abs2plus   reactions with |sum(nu)| = 1, >= 2
    sum_abs_dnu, max_abs_dnu     |sum(nu)| summed / maximised over reactions.
                                 sum(nu) != 0 means the equilibrium ratio depends
                                 on the overall concentration scale.
    mean_rxn_size                mean number of species per reaction
    n_rxn_shape_A_B              reactions by (species on one side, species on the
                                 other), unordered: 1_1 isomerisation-like,
                                 1_2 and 1_3 association/dissociation, 2_2
                                 exchange, 2_3, 3_3, other
    max_rxn_order, mean_rxn_order, n_rxn_order_ge3
                                 mass-action order of a reaction = the larger of
                                 its two directional molecularities
                                 (sum of |nu| on one side)
    type_entropy                 Shannon entropy (nats) of the distribution of
                                 reactions over the matched elementary types

C. Species level (degree = number of reactions a species takes part in)
    n_species_deg0, deg1, deg2, deg3plus, max_species_degree, mean_species_degree
    n_species_nu2                species appearing with |nu| = 2 in some reaction
    n_species_mixed_nu           species appearing with DIFFERENT |nu| in different
                                 reactions (unequal stoichiometry of the same
                                 species across competing pathways)
    sum_nu_spread                sum over species of (max|nu| - min|nu|)

D. Graph topology
    n_components, n_species_largest_component
    cyclomatic_number            |E| - |V| + components of the bipartite graph
    rxn_coupling_density         fraction of reaction pairs sharing >= 1 species
    mean_rxn_neighbours          mean number of other reactions sharing a species

E. Stoichiometric / CRNT quantities
    stoich_rank                  rank of the stoichiometric matrix N
    n_conservation_laws          n_species - rank(N)
    n_independent_cycles         n_reactions - rank(N)
    n_rxns_in_cycles             reactions with non-zero weight in some cycle
                                 (same definition as in nets_final_cons.py; these
                                 reactions are never made irreversible)
    n_complexes, n_linkage_classes
    deficiency                   n_complexes - n_linkage_classes - rank(N)
                                 (Feinberg).  With every reaction reversible,
                                 deficiency 0 means one equilibrium per
                                 stoichiometric compatibility class.
    n_species_conserved          species lying in the support of a non-negative
                                 conservation law.  By LP duality these are exactly
                                 the species whose yield LP in compute_yields.py is
                                 bounded; the others get NaN yields.
    is_conservative              1 if every species is conserved
    stoich_density               n_edges / (n_species * n_reactions)
    stoich_log10_cond            log10 of largest / smallest non-zero singular
                                 value of N

F. Substrate-dependent descriptors (written only when --parquet_dir is given)
    A "substrate set" is the set of species given non-zero initial concentration
    in a CRN, i.e. the 'reactants' column of <filebase>_crns.parquet.  Every
    descriptor below is computed for each distinct substrate set found in that
    file and then averaged over the sets (NaN-aware), exactly as
    graph_correlation.py averages its substrate-dependent properties.  Only sets
    that produced at least one CRN appear in the file, so the averages describe
    the same population on which switchability is measured.

    Definitions (all independent of the direction a reaction is written in):
      ACTIVE   a reaction is active for a species set X if every species of one
               of its two sides is in X.  Then a mass-action flux can flow in that
               direction.  This is the same test as has_non_zero_tuple() in
               nets_final_cons.py, so "active at t=0" is exactly the condition for
               a CRN to be recorded at all.
      TOUCHED  a reaction containing at least one species of X.
      CLOSURE  the species that can ever become non-zero: starting from the
               substrates, repeatedly add all species of every active reaction
               until nothing changes.  This is reachability with AND logic (a
               reaction needs a COMPLETE side present), so it is stricter than
               the path lengths used in graph_correlation.py.

    sub_n_sets                   distinct substrate sets in the file
    sub_frac_sets_present        sets present / C(n_species, set size): the share
                                 of all possible substrate choices that gave a CRN
    sub_n_rxn_touched            reactions touched by a substrate
    sub_n_rxn_active0            reactions active at t = 0
    sub_act0_b ... sub_act0_p    active-at-t=0 reactions of each elementary type
    sub_closure_n_species        species in the closure (substrates included)
    sub_closure_n_rxn            reactions active in the closure
    sub_closure_depth            rounds the closure needs; 1 means everything that
                                 can be made is made directly from the substrates,
                                 larger values mean longer cascades (late species
                                 are produced in small amounts by t = 1)
    sub_reach_b ... sub_reach_p  reactions of each type active in the closure
    sub_n_species_synergy        species reachable from the joint substrate set but
    sub_n_rxn_synergy            (reactions) from none of the substrates alone;
                                 NaN for a single substrate
    sub_n_edges                  substrate-reaction edges
    sub_n_coef_abs1/_abs2plus    those edges with |nu| = 1 / >= 2
    sub_mean_abs_nu              mean |nu| over those edges
    sub_n_mixed_nu               substrates entering with different |nu| in
                                 different reactions
    sub_mean_degree, sub_min_degree, sub_max_degree
                                 reactions per substrate
    sub_n_rxn_multi              reactions containing >= 2 substrates
    sub_n_pairs_coupled          substrate pairs occurring together in some
                                 reaction (NaN for a single substrate)
    sub_n_components             connected components of the network containing a
                                 substrate (1 = all substrates in one component)

Usage
-----
    python elementary_graph_composition.py <gml_dir> <output_csv>
                                           [--orientation_sensitive]
                                           [--file_list basenames.txt]
                                           [--parquet_dir DIR]
                                           [--suffix_crns _crns.parquet]
"""

import os
import sys
import csv
import math
import itertools
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
from scipy.linalg import null_space
from scipy.optimize import linprog


TOL = 1e-12     # cycle-membership tolerance, same as nets_final_cons.py
NAN = float('nan')

# =============================================================================
# Library of elementary graphs, read from the figure (panels b-p).
# Each entry: signed stoichiometric coefficients of the species attached to
# one reaction node (negative = reactant side, positive = product side).
# CHECK THIS TABLE AGAINST THE FIGURE before trusting any downstream result.
# =============================================================================
ELEMENTARY = {
    'b': (-1, +1),                      # A <=> B
    'c': (-2, +1),                      # 2A <=> B
    'd': (-2, +2),                      # 2A <=> 2B
    'e': (-1, -1, +1),                  # A + B <=> C
    'f': (-2, -1, +1),                  # 2A + B <=> C
    'g': (-2, +1, +1),                  # 2A <=> B + C
    'h': (-2, -1, +2),                  # 2A + B <=> 2C
    'i': (-1, -1, +1, +1),              # A + B <=> C + D
    'j': (-1, -1, -1, +2),              # A + B + C <=> 2D
    'k': (-2, -1, +1, +1),              # 2A + B <=> C + D
    'l': (-1, -1, -1, +1),              # A + B + C <=> D
    'm': (-2, -1, +1, +2),              # 2A + B <=> C + 2D
    'n': (-2, -1, +1, +1, +1),          # 2A + B <=> C + D + E
    'o': (-1, -1, -1, +1, +1),          # A + B + C <=> D + E
    'p': (-1, -1, -1, +1, +1, +1),      # A + B + C <=> D + E + F
}
LABELS = list(ELEMENTARY)               # b, c, ..., p in figure order

SHAPE_KEYS = ['1_1', '1_2', '1_3', '2_2', '2_3', '3_3', 'other']


def signature(coeffs, orientation_sensitive):
    """
    Canonical key for a reaction star: the sorted tuple of signed coefficients.
    When orientation does not matter, the key of the reversed reaction (all
    signs flipped) is built as well and the lexicographically smaller of the
    two is used, so both directions of one reaction share a key.
    """
    forward = tuple(sorted(int(c) for c in coeffs))
    if orientation_sensitive:
        return forward
    backward = tuple(sorted(-int(c) for c in coeffs))
    return min(forward, backward)


def build_lookup(orientation_sensitive):
    """Map canonical signature -> panel letter; raise if two panels collide."""
    lookup = {}
    for label, coeffs in ELEMENTARY.items():
        key = signature(coeffs, orientation_sensitive)
        if key in lookup:
            raise ValueError(
                f"Panels '{lookup[key]}' and '{label}' are indistinguishable "
                f"under the current orientation setting.")
        lookup[key] = label
    return lookup


def fmt_signature(key):
    """Comma-free readable form of a signature, e.g. '-1;-1;+3'."""
    return ';'.join(f"{c:+d}" for c in key)


# =============================================================================
# Matrix-level helpers
# =============================================================================

def svd_summary(N):
    """
    Return (rank, log10 condition number over the non-zero singular values).
    The rank tolerance is the one numpy.linalg.matrix_rank uses, so the rank
    agrees with the other scripts in this project.
    """
    if N.size == 0:
        return 0, NAN
    sv = np.linalg.svd(N, compute_uv=False)
    if sv.max() == 0:
        return 0, NAN
    tol = sv.max() * max(N.shape) * np.finfo(float).eps
    nz = sv[sv > tol]
    return len(nz), float(np.log10(nz.max() / nz.min()))


def conserved_species_count(N):
    """
    Number of species lying in the support of a non-negative conservation law,
    i.e. a vector y >= 0 with N^T y = 0 and y_s > 0.

    One LP answers it for all species at once: maximise sum(t) subject to
    t_s <= y_s, 0 <= t_s <= 1, y >= 0, N^T y = 0.  The set of admissible y is a
    convex cone, so y can be rescaled freely and the optimum equals the number
    of species that are positive in at least one admissible y.

    By LP duality this is also the number of species for which the yield LP
    in compute_yields.py (maximise the increase of species P subject to no
    species going negative) has a finite optimum.
    """
    n_sp, n_rx = N.shape
    if n_sp == 0:
        return 0
    if n_rx == 0:
        return n_sp                      # nothing reacts: all trivially conserved
    c = np.concatenate([np.zeros(n_sp), -np.ones(n_sp)])
    A_ub = np.hstack([-np.eye(n_sp), np.eye(n_sp)])          # t - y <= 0
    A_eq = np.hstack([N.T, np.zeros((n_rx, n_sp))])          # N^T y = 0
    bounds = [(0, None)] * n_sp + [(0, 1)] * n_sp
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n_sp),
                  A_eq=A_eq, b_eq=np.zeros(n_rx),
                  bounds=bounds, method='highs')
    if not res.success:
        return -1                        # flag a solver failure visibly
    return int(round(-res.fun))


# =============================================================================
# Descriptors that need more than the type counts
# =============================================================================

def extra_descriptors(G, species, reactions, stars, N, counts, n_matched):
    """
    Compute groups A-E of the module docstring (everything except the 15 type
    counts and the identification columns).

    stars[r]  : list of (species_label, signed_coefficient) for reaction r
    counts    : dict panel letter -> number of reactions of that type
    """
    n_sp, n_rx = len(species), len(reactions)
    out = {}

    # ---- A. coefficient level ------------------------------------------------
    all_abs = [abs(c) for r in reactions for _, c in stars[r]]
    n_edges = len(all_abs)
    out['n_edges']         = n_edges
    out['n_coef_abs1']     = sum(1 for a in all_abs if a == 1)
    out['n_coef_abs2']     = sum(1 for a in all_abs if a == 2)
    out['n_coef_abs3plus'] = sum(1 for a in all_abs if a >= 3)
    out['sum_abs_nu']      = sum(all_abs)
    out['max_abs_nu']      = max(all_abs) if all_abs else 0
    out['mean_abs_nu']     = round(sum(all_abs) / n_edges, 4) if n_edges else NAN

    # ---- B. reaction level ---------------------------------------------------
    n_dnu1 = n_dnu2p = 0
    max_abs_dnu = 0
    shape_counts = {k: 0 for k in SHAPE_KEYS}
    orders = []
    for r in reactions:
        cs = [c for _, c in stars[r]]
        adnu = abs(sum(cs))
        n_dnu1  += int(adnu == 1)
        n_dnu2p += int(adnu >= 2)
        max_abs_dnu = max(max_abs_dnu, adnu)

        # Number of species on each side, taken unordered so the label does not
        # depend on the direction the reaction is written in.
        n_left  = sum(1 for c in cs if c < 0)
        n_right = sum(1 for c in cs if c > 0)
        shape = '_'.join(str(k) for k in sorted((n_left, n_right)))
        shape_counts[shape if shape in SHAPE_KEYS else 'other'] += 1

        # Mass-action order of each direction; a reaction's order is the larger.
        left_order  = sum(-c for c in cs if c < 0)
        right_order = sum(c for c in cs if c > 0)
        orders.append(max(left_order, right_order))

    out['n_dnu_abs1']      = n_dnu1
    out['n_dnu_abs2plus']  = n_dnu2p
    out['max_abs_dnu']     = max_abs_dnu
    for k in SHAPE_KEYS:
        out['n_rxn_shape_' + k] = shape_counts[k]
    out['max_rxn_order']   = max(orders) if orders else 0
    out['mean_rxn_order']  = round(float(np.mean(orders)), 4) if orders else NAN
    out['n_rxn_order_ge3'] = sum(1 for o in orders if o >= 3)

    if n_matched > 0:
        p = np.array([counts[l] for l in LABELS], dtype=float) / n_matched
        p = p[p > 0]
        # "+ 0.0" turns an IEEE negative zero (single type) into plain 0.0
        out['type_entropy'] = round(float(-np.sum(p * np.log(p))), 4) + 0.0
    else:
        out['type_entropy'] = NAN

    # ---- C. species level ----------------------------------------------------
    sp_rxns = {s: [] for s in species}      # reaction indices per species
    sp_abs  = {s: [] for s in species}      # |nu| values per species
    for j, r in enumerate(reactions):
        for s, c in stars[r]:
            sp_rxns[s].append(j)
            sp_abs[s].append(abs(c))
    deg = np.array([len(sp_rxns[s]) for s in species])
    out['n_species_deg0']     = int(np.sum(deg == 0))
    out['n_species_deg1']     = int(np.sum(deg == 1))
    out['n_species_deg2']     = int(np.sum(deg == 2))
    out['n_species_deg3plus'] = int(np.sum(deg >= 3))
    out['max_species_degree'] = int(deg.max()) if n_sp else 0
    out['mean_species_degree'] = round(float(deg.mean()), 4) if n_sp else NAN
    out['n_species_nu2'] = sum(1 for s in species if 2 in sp_abs[s])
    out['n_species_mixed_nu'] = sum(1 for s in species
                                    if len(set(sp_abs[s])) > 1)
    out['sum_nu_spread'] = sum(max(sp_abs[s]) - min(sp_abs[s])
                               for s in species if sp_abs[s])

    # ---- D. graph topology ---------------------------------------------------
    U = G.to_undirected() if G.is_directed() else G
    comps = list(nx.connected_components(U))
    sp_set = set(species)
    out['n_components'] = len(comps)
    out['n_species_largest_component'] = max(
        (len(c & sp_set) for c in comps), default=0)
    out['cyclomatic_number'] = (U.number_of_edges() - U.number_of_nodes()
                                + len(comps))

    # Two reactions are "coupled" if they share at least one species.
    coupled = set()
    for s in species:
        rl = sorted(sp_rxns[s])
        for a in range(len(rl)):
            for b in range(a + 1, len(rl)):
                coupled.add((rl[a], rl[b]))
    n_pairs = n_rx * (n_rx - 1) / 2
    out['rxn_coupling_density'] = (round(len(coupled) / n_pairs, 4)
                                   if n_pairs > 0 else NAN)
    out['mean_rxn_neighbours'] = (round(2 * len(coupled) / n_rx, 4)
                                  if n_rx > 0 else NAN)

    # ---- E. stoichiometric / CRNT -------------------------------------------
    rank, log10_cond = svd_summary(N)
    out['stoich_rank']          = rank
    out['n_conservation_laws']  = n_sp - rank
    out['n_independent_cycles'] = n_rx - rank

    # Reactions with non-zero weight in some stoichiometric cycle (null space
    # of N).  Same definition and tolerance as reactions_in_cycles() in
    # nets_final_cons.py.  The criterion is basis independent: a reaction is in
    # a cycle iff its row of the null-space basis is not identically zero.
    if n_sp and n_rx:
        ns = null_space(N)
        in_cycle = np.zeros(n_rx, dtype=bool)
        for j in range(ns.shape[1]):
            in_cycle |= np.abs(ns[:, j]) > TOL
        out['n_rxns_in_cycles'] = int(in_cycle.sum())
    else:
        out['n_rxns_in_cycles'] = 0

    # Complexes are the distinct reactant/product sides, as multisets
    # {(species, |nu|)}; the same complex can occur in several reactions and on
    # either side.  Linkage classes are the connected components of the graph
    # whose nodes are complexes and whose edges are reactions.
    cid = {}
    H = nx.Graph()
    for r in reactions:
        left  = frozenset((s, -c) for s, c in stars[r] if c < 0)
        right = frozenset((s,  c) for s, c in stars[r] if c > 0)
        a = cid.setdefault(left,  len(cid))
        b = cid.setdefault(right, len(cid))
        H.add_edge(a, b)
    n_complexes = len(cid)
    n_linkage = nx.number_connected_components(H) if n_complexes else 0
    out['n_complexes']       = n_complexes
    out['n_linkage_classes'] = n_linkage
    out['deficiency']        = n_complexes - n_linkage - rank

    n_cov = conserved_species_count(N)
    out['n_species_conserved'] = n_cov
    out['is_conservative']     = int(n_cov == n_sp)

    out['stoich_density']   = (round(n_edges / (n_sp * n_rx), 4)
                               if n_sp and n_rx else NAN)
    out['stoich_log10_cond'] = (round(log10_cond, 4)
                                if np.isfinite(log10_cond) else NAN)
    return out


# =============================================================================
# F. Substrate-dependent descriptors (optional; need the *_crns.parquet files)
# =============================================================================

SUB_PER_SET_FIELDS = (
    ['sub_n_rxn_touched', 'sub_n_rxn_active0']
    + ['sub_act0_' + l for l in LABELS]
    + ['sub_closure_n_species', 'sub_closure_n_rxn', 'sub_closure_depth']
    + ['sub_reach_' + l for l in LABELS]
    + ['sub_n_species_synergy', 'sub_n_rxn_synergy',
       'sub_n_edges', 'sub_n_coef_abs1', 'sub_n_coef_abs2plus',
       'sub_mean_abs_nu', 'sub_n_mixed_nu',
       'sub_mean_degree', 'sub_min_degree', 'sub_max_degree',
       'sub_n_rxn_multi', 'sub_n_pairs_coupled', 'sub_n_components']
)
SUB_FIELDS = ['sub_n_sets', 'sub_frac_sets_present'] + SUB_PER_SET_FIELDS


def popcount(x):
    return bin(x).count('1')


def substrate_descriptors(substrate_sets, G, species, reactions, stars,
                          rx_labels):
    """
    Compute the F-group descriptors for every substrate set and average them.

    Species and reactions are encoded as bits of Python integers, so that the
    closure iteration reduces to a few integer operations per reaction.

    substrate_sets : list of frozenset of species labels
    rx_labels      : elementary-type letter of each reaction (None = unmatched)
    """
    n_sp, n_rx = len(species), len(reactions)
    sp_bit = {s: 1 << i for i, s in enumerate(species)}

    unknown = {s for R in substrate_sets for s in R if s not in sp_bit}
    if unknown:
        raise ValueError(f"substrate species not in the GML: {sorted(unknown)}")

    # Each reaction as two bitmasks: species with nu < 0 and species with nu > 0.
    # Which one is called "left" does not matter, every use below is symmetric.
    lefts, rights = [], []
    for r in reactions:
        lm = rm = 0
        for s, c in stars[r]:
            if c < 0:
                lm |= sp_bit[s]
            elif c > 0:
                rm |= sp_bit[s]
        lefts.append(lm)
        rights.append(rm)
    sides_union = [l | r for l, r in zip(lefts, rights)]
    label_idx = [LABELS.index(l) if l is not None else -1 for l in rx_labels]

    # Per species: (reaction index, |nu|) for every reaction it takes part in.
    sp_edges = {s: [] for s in species}
    for j, r in enumerate(reactions):
        for s, c in stars[r]:
            sp_edges[s].append((j, abs(c)))

    U = G.to_undirected() if G.is_directed() else G
    comp_id = {}
    for k, comp in enumerate(nx.connected_components(U)):
        for node in comp:
            comp_id[node] = k

    def active_mask(present):
        """Bitmask of reactions having a complete side inside `present`.
        A side must be non-empty to count (an empty side triggers nothing)."""
        m = 0
        for j in range(n_rx):
            lm, rm = lefts[j], rights[j]
            if (lm != 0 and not (lm & ~present)) or \
               (rm != 0 and not (rm & ~present)):
                m |= 1 << j
        return m

    def closure(start):
        """Return (species mask, number of growth rounds, active-reaction mask)."""
        present, depth = start, 0
        while True:
            act = active_mask(present)
            new = present
            for j in range(n_rx):
                if (act >> j) & 1:
                    new |= sides_union[j]
            if new == present:
                return present, depth, act
            present, depth = new, depth + 1

    def type_counts(mask):
        c = [0] * len(LABELS)
        for j in range(n_rx):
            if (mask >> j) & 1 and label_idx[j] >= 0:
                c[label_idx[j]] += 1
        return c

    single_cache = {}
    def single(s):
        if s not in single_cache:
            present, _, act = closure(sp_bit[s])
            single_cache[s] = (present, act)
        return single_cache[s]

    per_set = []
    for R in substrate_sets:
        Rl = sorted(R)
        k = len(Rl)
        Rmask = sum(sp_bit[s] for s in Rl)
        v = {}

        act0 = active_mask(Rmask)
        v['sub_n_rxn_touched'] = sum(1 for u in sides_union if u & Rmask)
        v['sub_n_rxn_active0'] = popcount(act0)
        for l, n in zip(LABELS, type_counts(act0)):
            v['sub_act0_' + l] = n

        present, depth, rmask = closure(Rmask)
        v['sub_closure_n_species'] = popcount(present)
        v['sub_closure_n_rxn']     = popcount(rmask)
        v['sub_closure_depth']     = depth
        for l, n in zip(LABELS, type_counts(rmask)):
            v['sub_reach_' + l] = n

        if k >= 2:
            # Anything reachable jointly but from no single substrate alone
            # needs reactions that require several substrates at once.
            union_sp = union_rx = 0
            for s in Rl:
                sp_m, rx_m = single(s)
                union_sp |= sp_m
                union_rx |= rx_m
            v['sub_n_species_synergy'] = popcount(present) - popcount(union_sp)
            v['sub_n_rxn_synergy']     = popcount(rmask) - popcount(union_rx)
            pairs = set()
            for u in sides_union:
                inside = [s for s in Rl if sp_bit[s] & u]
                pairs.update(itertools.combinations(inside, 2))
            v['sub_n_pairs_coupled'] = len(pairs)
        else:
            v['sub_n_species_synergy'] = NAN
            v['sub_n_rxn_synergy']     = NAN
            v['sub_n_pairs_coupled']   = NAN

        edges = [a for s in Rl for _, a in sp_edges[s]]
        degs = [len(sp_edges[s]) for s in Rl]
        v['sub_n_edges']         = len(edges)
        v['sub_n_coef_abs1']     = sum(1 for a in edges if a == 1)
        v['sub_n_coef_abs2plus'] = sum(1 for a in edges if a >= 2)
        v['sub_mean_abs_nu']     = float(np.mean(edges)) if edges else NAN
        v['sub_n_mixed_nu'] = sum(1 for s in Rl
                                  if len({a for _, a in sp_edges[s]}) > 1)
        v['sub_mean_degree'] = float(np.mean(degs))
        v['sub_min_degree']  = min(degs)
        v['sub_max_degree']  = max(degs)
        v['sub_n_rxn_multi'] = sum(1 for u in sides_union
                                   if popcount(u & Rmask) >= 2)
        v['sub_n_components'] = len({comp_id[s] for s in Rl})
        per_set.append(v)

    out = {f: NAN for f in SUB_FIELDS}
    out['sub_n_sets'] = len(substrate_sets)
    if not per_set:
        return out
    for f in SUB_PER_SET_FIELDS:
        vals = np.array([v[f] for v in per_set], dtype=float)
        finite = vals[np.isfinite(vals)]
        out[f] = round(float(finite.mean()), 4) if finite.size else NAN

    # Share of all possible substrate choices (of the usual set size) that
    # actually produced a CRN.
    k_mode = Counter(len(R) for R in substrate_sets).most_common(1)[0][0]
    n_k = sum(1 for R in substrate_sets if len(R) == k_mode)
    total = math.comb(n_sp, k_mode) if n_sp >= k_mode else 0
    out['sub_frac_sets_present'] = round(n_k / total, 4) if total else NAN
    return out


def substrate_block(crns_path, G, species, reactions, stars, rx_labels):
    """
    Read the substrate sets of one network from its crns parquet and return the
    averaged F-group descriptors.  Only the 'reactants' column is read, so the
    large rate-constant and concentration columns never enter memory.
    """
    empty = {f: NAN for f in SUB_FIELDS}
    empty['sub_n_sets'] = 0
    if not os.path.exists(crns_path):
        return empty
    try:
        col = pd.read_parquet(crns_path, columns=['reactants'])['reactants']
        sets = {frozenset(str(x) for x in r) for r in col}
        sets = sorted(sets, key=lambda s: sorted(s))
        return substrate_descriptors(sets, G, species, reactions, stars,
                                     rx_labels)
    except Exception as e:
        print(f"  WARNING substrate block failed for {crns_path}: {e}",
              file=sys.stderr)
        return empty


# Column order of the extra descriptors (must match extra_descriptors()).
EXTRA_FIELDS = (
    ['n_edges', 'n_coef_abs1', 'n_coef_abs2', 'n_coef_abs3plus',
     'sum_abs_nu', 'max_abs_nu', 'mean_abs_nu']
    + ['n_dnu_abs1', 'n_dnu_abs2plus', 'max_abs_dnu']
    + ['n_rxn_shape_' + k for k in SHAPE_KEYS]
    + ['max_rxn_order', 'mean_rxn_order', 'n_rxn_order_ge3', 'type_entropy']
    + ['n_species_deg0', 'n_species_deg1', 'n_species_deg2',
       'n_species_deg3plus', 'max_species_degree', 'mean_species_degree',
       'n_species_nu2', 'n_species_mixed_nu', 'sum_nu_spread']
    + ['n_components', 'n_species_largest_component', 'cyclomatic_number',
       'rxn_coupling_density', 'mean_rxn_neighbours']
    + ['stoich_rank', 'n_conservation_laws', 'n_independent_cycles',
       'n_rxns_in_cycles', 'n_complexes', 'n_linkage_classes', 'deficiency',
       'n_species_conserved', 'is_conservative', 'stoich_density',
       'stoich_log10_cond']
)

FIELDNAMES = (
    ['filebase', 'n_species', 'n_reactions', 'n_matched', 'n_other',
     'n_types_present', 'types_present']
    + ['n_' + l for l in LABELS]
    + ['other_signatures', 'n_nonunit_rxns', 'n_dnu_zero_rxns',
       'sum_abs_dnu', 'mean_rxn_size']
    + EXTRA_FIELDS
)


# =============================================================================
# Analysis of one GML file
# =============================================================================

def analyse_gml(path, lookup, orientation_sensitive, crns_path=None):
    G = nx.read_gml(path)

    species   = [n for n, d in G.nodes(data=True)
                 if d.get('bipartite') == 'species']
    reactions = [n for n, d in G.nodes(data=True)
                 if d.get('bipartite') == 'reactions']
    sp_index = {s: i for i, s in enumerate(species)}
    rx_index = {r: j for j, r in enumerate(reactions)}

    # One pass over the edges collects every reaction star and the
    # stoichiometric matrix N (species x reactions).  Testing which endpoint is
    # the reaction makes this independent of the stored edge direction.
    stars = {r: [] for r in reactions}
    N = np.zeros((len(species), len(reactions)))
    for u, v, d in G.edges(data=True):
        if u in rx_index and v in sp_index:
            r, s = u, v
        elif v in rx_index and u in sp_index:
            r, s = v, u
        else:
            continue
        c = d.get('stoich_coeff')
        if c is None:
            raise ValueError(f"edge ({u},{v}) has no stoich_coeff attribute")
        c = int(round(float(c)))
        stars[r].append((s, c))
        N[sp_index[s], rx_index[r]] += c

    counts = {label: 0 for label in LABELS}
    other = {}
    n_nonunit = n_dnu_zero = sum_abs_dnu = 0
    sizes = []
    rx_labels = []      # elementary-type letter of each reaction (None = unmatched)
    for r in reactions:
        cs = [c for _, c in stars[r]]
        label = lookup.get(signature(cs, orientation_sensitive))
        rx_labels.append(label)
        if label is None:
            key = signature(cs, orientation_sensitive)
            other[key] = other.get(key, 0) + 1
        else:
            counts[label] += 1
        dnu = sum(cs)
        sum_abs_dnu += abs(dnu)
        n_dnu_zero  += int(dnu == 0)
        n_nonunit   += int(any(abs(c) >= 2 for c in cs))
        sizes.append(len(cs))

    n_matched = sum(counts.values())

    row = {
        'filebase'        : os.path.splitext(os.path.basename(path))[0],
        'n_species'       : len(species),
        'n_reactions'     : len(reactions),
        'n_matched'       : n_matched,
        'n_other'         : sum(other.values()),
        'n_types_present' : sum(1 for l in LABELS if counts[l] > 0),
        'types_present'   : '|'.join(l for l in LABELS if counts[l] > 0),
    }
    for label in LABELS:
        row['n_' + label] = counts[label]
    row['other_signatures'] = '|'.join(
        f"{fmt_signature(k)}:{v}" for k, v in sorted(other.items()))
    row['n_nonunit_rxns']  = n_nonunit
    row['n_dnu_zero_rxns'] = n_dnu_zero
    row['sum_abs_dnu']     = sum_abs_dnu
    row['mean_rxn_size']   = (round(float(np.mean(sizes)), 4)
                              if sizes else NAN)
    row.update(extra_descriptors(G, species, reactions, stars, N,
                                 counts, n_matched))
    if crns_path is not None:
        row.update(substrate_block(crns_path, G, species, reactions, stars,
                                   rx_labels))
    return row


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Count the 15 elementary reaction graphs in each GML file '
                    'and compute additional stoichiometric/topological '
                    'descriptors.')
    parser.add_argument('gml_dir',    type=str, help='Directory with *.gml files.')
    parser.add_argument('output_csv', type=str, help='Output CSV path.')
    parser.add_argument('--orientation_sensitive', action='store_true',
                        help='Require an exact signed match instead of '
                             'treating a reaction and its reverse as equal.')
    parser.add_argument('--file_list', type=str, default=None,
                        help='Text file with GML basenames to process '
                             '(one per line, with or without .gml).')
    parser.add_argument('--parquet_dir', type=str, default=None,
                        help='Directory with <filebase>_crns.parquet files.  '
                             'If given, the substrate-dependent (sub_*) '
                             'columns are added.')
    parser.add_argument('--suffix_crns', type=str, default='_crns.parquet')
    args = parser.parse_args()

    if not os.path.isdir(args.gml_dir):
        raise NotADirectoryError(f"GML directory not found: {args.gml_dir}")
    if args.parquet_dir and not os.path.isdir(args.parquet_dir):
        raise NotADirectoryError(
            f"Parquet directory not found: {args.parquet_dir}")

    lookup = build_lookup(args.orientation_sensitive)

    if args.file_list:
        with open(args.file_list) as fh:
            names = [ln.strip() for ln in fh if ln.strip()]
        files = [n if n.endswith('.gml') else n + '.gml' for n in names]
    else:
        files = sorted(f for f in os.listdir(args.gml_dir)
                       if f.endswith('.gml'))

    print(f"GML files to process : {len(files)}", flush=True)
    print(f"Orientation          : "
          f"{'signed (exact)' if args.orientation_sensitive else 'reaction == its reverse'}",
          flush=True)

    totals = {l: 0 for l in LABELS}
    total_rxn = 0
    n_ok = n_err = n_with_other = 0
    n_def0 = n_cons = n_solver_fail = n_no_parquet = 0

    fieldnames = FIELDNAMES + (SUB_FIELDS if args.parquet_dir else [])

    # Rows are written as they are produced, so memory does not grow with the
    # number of GML files.
    with open(args.output_csv, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        for i, fname in enumerate(files, 1):
            path = os.path.join(args.gml_dir, fname)
            try:
                crns_path = None
                if args.parquet_dir:
                    crns_path = os.path.join(
                        args.parquet_dir,
                        os.path.splitext(fname)[0] + args.suffix_crns)
                    n_no_parquet += int(not os.path.exists(crns_path))
                row = analyse_gml(path, lookup, args.orientation_sensitive,
                                  crns_path)
            except Exception as e:
                print(f"  ERROR {fname}: {e}", file=sys.stderr)
                n_err += 1
                continue

            writer.writerow(row)
            n_ok += 1
            n_with_other  += int(row['n_other'] > 0)
            n_def0        += int(row['deficiency'] == 0)
            n_cons        += int(row['is_conservative'] == 1)
            n_solver_fail += int(row['n_species_conserved'] < 0)
            total_rxn += row['n_reactions']
            for l in LABELS:
                totals[l] += row['n_' + l]

            if i % 2000 == 0:
                print(f"  {i}/{len(files)} files", flush=True)

    print(f"\nProcessed OK              : {n_ok}", flush=True)
    print(f"Errors                    : {n_err}", flush=True)
    print(f"Files with n_other > 0    : {n_with_other}", flush=True)
    print(f"Files with deficiency 0   : {n_def0}", flush=True)
    print(f"Conservative networks     : {n_cons}", flush=True)
    if args.parquet_dir:
        print(f"GML files without a crns parquet : {n_no_parquet} "
              f"(their sub_* columns are NaN)", flush=True)
    if n_solver_fail:
        print(f"WARNING: conservation LP failed for {n_solver_fail} files "
              f"(n_species_conserved = -1)", flush=True)
    print(f"Total reactions           : {total_rxn}", flush=True)
    print("Reactions per elementary type (all files):", flush=True)
    for l in LABELS:
        share = 100.0 * totals[l] / total_rxn if total_rxn else 0.0
        print(f"  {l}  {ELEMENTARY[l]!s:<28} {totals[l]:>10}  ({share:5.1f}%)",
              flush=True)
    print(f"Output written to {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
