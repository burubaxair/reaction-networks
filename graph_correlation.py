"""
Compute graph-theoretic properties of reaction networks and correlate them
with dynamic summary statistics from batch_stats.py and
batch_kinetics_vs_topology.py.

For each network the script:
  1. Reads the GML file to get the bipartite reaction network graph G.
  2. Computes whole-graph properties (independent of reactant choice).
  3. Reads the meta/crns Parquet files to get the reactant combinations
     actually present in the data.
  4. For each unique reactant combination, computes reactant-dependent
     graph properties.
  5. Averages reactant-dependent properties across all reactant combinations
     so the final output has one row per network (matching batch_stats.py
     and batch_kinetics_vs_topology.py output).

Output CSV: one row per network, columns described in detail below.

Usage
-----
    python graph_correlation.py
        <gml_dir>           directory containing *.gml files
        <parquet_dir>       directory containing *_meta.parquet and *_crns.parquet
        <output_csv>        path for the output CSV file
        [--suffix_meta _meta.parquet]
        [--suffix_crns _crns.parquet]
        [--min_crns N]      minimum CRNs per reactant group (default 10,
                            used only to infer which reactant combinations
                            are well-represented; all combinations in the
                            parquet file are used for graph properties)
"""

import io
import os
import sys
import argparse
import warnings

import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import bipartite
from scipy.stats import kruskal

warnings.filterwarnings('ignore')   # suppress scipy / networkx minor warnings


# =============================================================================
# Helpers
# =============================================================================

def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


def safe(func, *args, default=np.nan, **kwargs):
    """
    Call func(*args, **kwargs) and return default on any exception.
    Used throughout to handle algorithms that fail on certain graph
    topologies (disconnected, no path, etc.) without crashing the script.
    """
    try:
        return func(*args, **kwargs)
    except Exception:
        return default


def nanmean(values):
    """Mean of a list/array, ignoring NaN."""
    a = np.array(values, dtype=float)
    return float(np.nanmean(a)) if len(a) > 0 else np.nan


def nanstd(values):
    a = np.array(values, dtype=float)
    valid = a[~np.isnan(a)]
    return float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan


# =============================================================================
# Graph preparation
# =============================================================================

def prepare_graphs(G_bipartite):
    """
    From the raw bipartite GML graph return several derived representations
    used by different property computations.

    Returns
    -------
    species   : list of str   species node names
    reactions : list of str   reaction node names
    G_undir   : undirected bipartite graph (original, undirected copy)
    G_dir     : directed graph where edges go
                  species -> reaction  (species is a reactant, coeff < 0)
                  reaction -> species  (species is a product,  coeff > 0)
                weighted by abs(stoich_coeff)
    G_species : undirected species-species projection
                (two species connected if they share a reaction)
    """
    species   = [n for n, d in G_bipartite.nodes(data=True)
                 if d.get('bipartite') == 'species']
    reactions = [n for n, d in G_bipartite.nodes(data=True)
                 if d.get('bipartite') == 'reactions']

    # Undirected copy (ignores edge direction if any)
    G_undir = G_bipartite.to_undirected()

    for u, v, d in G_undir.edges(data=True):
        d['abs_coeff'] = abs(d['stoich_coeff'])

    # Directed graph encoding reaction direction:
    #   reactant species  ->  reaction node   (consumes the species)
    #   reaction node     ->  product species  (produces the species)
    G_dir = nx.DiGraph()
    G_dir.add_nodes_from(G_bipartite.nodes(data=True))
    for u, v, data in G_bipartite.edges(data=True):
        coeff = data.get('stoich_coeff', data.get('weight', 1))
        # Determine which node is species and which is reaction
        u_type = G_bipartite.nodes[u].get('bipartite')
        v_type = G_bipartite.nodes[v].get('bipartite')
        w = abs(coeff) if coeff else 1
        if u_type == 'species' and v_type == 'reactions':
            if coeff < 0:
                G_dir.add_edge(u, v, weight=w)   # reactant -> reaction
            else:
                G_dir.add_edge(v, u, weight=w)   # reaction -> product
        elif u_type == 'reactions' and v_type == 'species':
            if coeff > 0:
                G_dir.add_edge(u, v, weight=w)   # reaction -> product
            else:
                G_dir.add_edge(v, u, weight=w)   # reactant -> reaction

    # Species-species projection: connect two species if they share a reaction
    # Use the set of species nodes for the bipartite projection
    species_set = set(species)
    G_species = bipartite.projected_graph(G_undir, species_set)

    return species, reactions, G_undir, G_dir, G_species


# =============================================================================
# Whole-graph properties (independent of reactant choice)
# =============================================================================

def compute_whole_graph_properties(G_undir, G_dir, G_species, species, reactions):
    """
    Returns a flat dict of scalar graph properties.

    All properties computed here do not depend on which species are
    designated as reactants.
    """
    props = {}

    n_species   = len(species)
    n_reactions = len(reactions)
    n_nodes     = G_undir.number_of_nodes()
    n_edges     = G_undir.number_of_edges()

    # ------------------------------------------------------------------
    # Basic counts
    # ------------------------------------------------------------------
    props['n_species']   = n_species
    props['n_reactions'] = n_reactions
    # Reaction-to-species ratio: higher = denser connectivity
    props['rxn_species_ratio'] = n_reactions / n_species if n_species > 0 else np.nan
    # Edge density of the full bipartite graph
    props['edge_density'] = nx.density(G_undir)

    # ------------------------------------------------------------------
    # Connectivity of the full bipartite graph
    # ------------------------------------------------------------------
    props['n_connected_components'] = nx.number_connected_components(G_undir)
    props['is_connected']           = int(nx.is_connected(G_undir))

    # ------------------------------------------------------------------
    # Path-length based measures on the undirected bipartite graph.
    # global_efficiency handles disconnected graphs (uses 0 for
    # unreachable pairs), so it is always defined.
    # diameter / radius / avg_shortest_path only defined for connected
    # graphs — we use safe() to return NaN if disconnected.
    # ------------------------------------------------------------------
    props['global_efficiency'] = safe(nx.global_efficiency, G_undir)
    props['diameter']          = safe(nx.diameter,          G_undir)
    props['radius']            = safe(nx.radius,            G_undir)
    # _harmonic_diameter is defined below; safe() catches any exception
    props['harmonic_diameter'] = safe(_harmonic_diameter, G_undir)
    props['avg_shortest_path']  = safe(
        nx.average_shortest_path_length, G_undir)

    # ------------------------------------------------------------------
    # Spectral properties of the undirected bipartite graph
    # These capture connectivity structure in the eigenvalue domain.
    # ------------------------------------------------------------------
    # Algebraic connectivity = second smallest Laplacian eigenvalue.
    # Zero means the graph is disconnected.
    # Weight = absolute stoich coefficient where available.
    props['algebraic_connectivity'] = safe(
        # nx.algebraic_connectivity, G_undir, weight='stoich_coeff')
        nx.algebraic_connectivity, G_undir, weight='abs_coeff')

    # Laplacian spectrum: largest eigenvalue (captures max degree / connectivity)
    lspec = safe(nx.laplacian_spectrum, G_undir,
                 # weight='stoich_coeff', default=None)
                 weight='abs_coeff', default=None)
    if lspec is not None:
        props['laplacian_lambda_max'] = float(np.max(lspec))
        props['laplacian_lambda_std'] = float(np.std(lspec))
    else:
        props['laplacian_lambda_max'] = np.nan
        props['laplacian_lambda_std'] = np.nan

    # Adjacency spectrum: spectral radius (largest eigenvalue of adj matrix)
    # captures connectivity density
    aspec = safe(nx.adjacency_spectrum, G_undir,
                 # weight='stoich_coeff', default=None)
                 weight='abs_coeff', default=None)
    if aspec is not None:
        props['adjacency_spectral_radius'] = float(np.max(np.abs(aspec.real)))
        props['adjacency_spectral_std']    = float(np.std(aspec.real))
    else:
        props['adjacency_spectral_radius'] = np.nan
        props['adjacency_spectral_std']    = np.nan

    # ------------------------------------------------------------------
    # s-metric: sum over edges of deg(u)*deg(v)
    # High s-metric means high-degree nodes tend to connect to other
    # high-degree nodes (assortative mixing).
    # ------------------------------------------------------------------
    props['s_metric'] = safe(nx.s_metric, G_undir, normalized=False)

    # ------------------------------------------------------------------
    # Bridges: edges whose removal disconnects the graph.
    # More bridges = more fragile connectivity.
    # ------------------------------------------------------------------
    n_bridges = safe(lambda G: sum(1 for _ in nx.bridges(G)), G_undir,
                     default=np.nan)
    props['n_bridges']   = n_bridges
    props['has_bridges'] = int(n_bridges > 0) if not np.isnan(n_bridges) else np.nan

    # ------------------------------------------------------------------
    # Degree statistics of species nodes only.
    # (Degree of a species node = number of reactions it participates in)
    # ------------------------------------------------------------------
    species_degrees = [G_undir.degree(s) for s in species]
    props['species_degree_mean'] = nanmean(species_degrees)
    props['species_degree_std']  = nanstd(species_degrees)
    props['species_degree_max']  = float(max(species_degrees)) if species_degrees else np.nan

    # ------------------------------------------------------------------
    # Degree statistics of reaction nodes.
    # (Degree of a reaction node = number of species it involves)
    # ------------------------------------------------------------------
    reaction_degrees = [G_undir.degree(r) for r in reactions]
    props['reaction_degree_mean'] = nanmean(reaction_degrees)
    props['reaction_degree_max']  = float(max(reaction_degrees)) if reaction_degrees else np.nan

    # ------------------------------------------------------------------
    # Centrality measures averaged over ALL nodes, then over SPECIES nodes.
    # ------------------------------------------------------------------
    # Betweenness: fraction of shortest paths passing through a node.
    # High betweenness species are bottlenecks.
    bc = safe(nx.betweenness_centrality, G_undir, normalized=True, default={})
    if bc:
        props['betweenness_mean_all']     = nanmean(list(bc.values()))
        props['betweenness_mean_species'] = nanmean([bc[s] for s in species])
        props['betweenness_std_species']  = nanstd([bc[s] for s in species])
    else:
        props['betweenness_mean_all']     = np.nan
        props['betweenness_mean_species'] = np.nan
        props['betweenness_std_species']  = np.nan

    # Closeness: inverse mean distance to all other nodes.
    cc = safe(nx.closeness_centrality, G_undir, default={})
    if cc:
        props['closeness_mean_species'] = nanmean([cc[s] for s in species])
        props['closeness_std_species']  = nanstd([cc[s] for s in species])
    else:
        props['closeness_mean_species'] = np.nan
        props['closeness_std_species']  = np.nan

    # Eccentricity: max shortest path from a node to any other.
    ecc = safe(nx.eccentricity, G_undir, default={})
    if ecc:
        props['eccentricity_mean_species'] = nanmean([ecc[s] for s in species])
        props['eccentricity_std_species']  = nanstd([ecc[s] for s in species])
    else:
        props['eccentricity_mean_species'] = np.nan
        props['eccentricity_std_species']  = np.nan

    # PageRank on undirected graph (treats edges as bidirectional).
    pr = safe(nx.pagerank, G_undir, default={})
    if pr:
        props['pagerank_mean_species'] = nanmean([pr[s] for s in species])
        props['pagerank_std_species']  = nanstd([pr[s] for s in species])
    else:
        props['pagerank_mean_species'] = np.nan
        props['pagerank_std_species']  = np.nan

    # ------------------------------------------------------------------
    # Species-species projection properties.
    # This graph connects two species if they co-participate in a reaction.
    # Its connectivity reflects how directly coupled the species are.
    # ------------------------------------------------------------------
    props['species_proj_density'] = nx.density(G_species)
    props['species_proj_components'] = nx.number_connected_components(G_species)
    props['species_proj_avg_clustering'] = safe(
        nx.average_clustering, G_species)

    return props


def _harmonic_diameter(G):
    """
    Harmonic diameter: reciprocal of the harmonic mean of all pairwise
    distances.  Defined for all graphs including disconnected ones
    (unreachable pairs contribute 0 to the harmonic mean).
    """
    n = G.number_of_nodes()
    if n < 2:
        return np.nan
    total = 0.0
    count = 0
    for source in G.nodes():
        lengths = nx.single_source_shortest_path_length(G, source)
        for target, d in lengths.items():
            if target != source and d > 0:
                total += 1.0 / d
                count += 1
    if total == 0:
        return np.nan
    harmonic_mean = total / (n * (n - 1))
    return 1.0 / harmonic_mean


# =============================================================================
# Reactant-dependent properties
# =============================================================================

def compute_reactant_properties(G_undir, G_dir, species, reactant_tuple):
    """
    Compute graph properties that depend on which species are reactants.

    Parameters
    ----------
    G_undir        : undirected bipartite graph
    G_dir          : directed bipartite graph
    species        : list of all species names
    reactant_tuple : tuple/list of reactant species names

    Returns a flat dict of scalar properties.
    """
    props = {}
    reactants    = list(reactant_tuple)
    non_reactants = [s for s in species if s not in set(reactants)]
    n_r = len(reactants)

    # ------------------------------------------------------------------
    # Mean shortest path from any reactant to any non-reactant species.
    # Measures how reachable the non-reactant species are from the
    # reactant set.  Short mean path = non-reactants easy to reach.
    # ------------------------------------------------------------------
    path_lengths = []
    for r in reactants:
        try:
            lengths = nx.single_source_shortest_path_length(G_undir, r)
            for t in non_reactants:
                if t in lengths:
                    path_lengths.append(lengths[t])
                # if t not in lengths: unreachable, not added (excluded from mean)
        except Exception:
            pass
    props['mean_path_reactant_to_nonreactant'] = nanmean(path_lengths)
    props['max_path_reactant_to_nonreactant']  = (
        float(max(path_lengths)) if path_lengths else np.nan)
    # Fraction of non-reactant species reachable from at least one reactant
    reachable = set()
    for r in reactants:
        try:
            lengths = nx.single_source_shortest_path_length(G_undir, r)
            reachable.update(s for s in non_reactants if s in lengths)
        except Exception:
            pass
    props['frac_nonreactant_reachable'] = (
        len(reachable) / len(non_reactants) if non_reactants else np.nan)

    # ------------------------------------------------------------------
    # Betweenness centrality of reactant nodes.
    # Do the reactants sit on many shortest paths between other nodes?
    # High betweenness reactants are topological hubs.
    # ------------------------------------------------------------------
    bc = safe(nx.betweenness_centrality, G_undir, normalized=True, default={})
    if bc:
        props['reactant_betweenness_mean'] = nanmean([bc.get(r, np.nan)
                                                      for r in reactants])
    else:
        props['reactant_betweenness_mean'] = np.nan

    # ------------------------------------------------------------------
    # Closeness centrality of reactant nodes.
    # How close is each reactant to all other nodes on average.
    # ------------------------------------------------------------------
    cc = safe(nx.closeness_centrality, G_undir, default={})
    if cc:
        props['reactant_closeness_mean'] = nanmean([cc.get(r, np.nan)
                                                    for r in reactants])
    else:
        props['reactant_closeness_mean'] = np.nan

    # ------------------------------------------------------------------
    # PageRank of reactant nodes.
    # How important are the reactants in the network's random-walk sense.
    # ------------------------------------------------------------------
    pr = safe(nx.pagerank, G_undir, default={})
    if pr:
        props['reactant_pagerank_mean'] = nanmean([pr.get(r, np.nan)
                                                   for r in reactants])
    else:
        props['reactant_pagerank_mean'] = np.nan

    # ------------------------------------------------------------------
    # Eccentricity of reactant nodes.
    # Max shortest path from a reactant to any other node.
    # ------------------------------------------------------------------
    ecc = safe(nx.eccentricity, G_undir, default={})
    if ecc:
        props['reactant_eccentricity_mean'] = nanmean([ecc.get(r, np.nan)
                                                       for r in reactants])
    else:
        props['reactant_eccentricity_mean'] = np.nan

    # ------------------------------------------------------------------
    # Resistance distance between reactant pairs (if n_r >= 2).
    # Electrical resistance analogy: low resistance = well-connected pair.
    # Averaged over all pairs of reactants.
    # ------------------------------------------------------------------
    if n_r >= 2:
        res_distances = []
        for i in range(n_r):
            for j in range(i+1, n_r):
                rd = safe(nx.resistance_distance,
                          G_undir, reactants[i], reactants[j],
                          weight=None, invert_weight=True,
                          default=np.nan)
                if not np.isnan(rd):
                    res_distances.append(rd)
        props['reactant_resistance_dist_mean'] = nanmean(res_distances)
    else:
        props['reactant_resistance_dist_mean'] = np.nan

    # ------------------------------------------------------------------
    # Pairwise efficiency between reactants (if n_r >= 2).
    # efficiency(G, u, v) = 1 / d(u,v); 0 if unreachable.
    # ------------------------------------------------------------------
    if n_r >= 2:
        efficiencies = []
        for i in range(n_r):
            for j in range(i+1, n_r):
                e = safe(nx.efficiency, G_undir, reactants[i], reactants[j],
                         default=np.nan)
                if not np.isnan(e):
                    efficiencies.append(e)
        props['reactant_pairwise_efficiency_mean'] = nanmean(efficiencies)
    else:
        props['reactant_pairwise_efficiency_mean'] = np.nan

    # ------------------------------------------------------------------
    # Local node connectivity between reactant pairs.
    # Min number of internal nodes whose removal disconnects the pair.
    # Measures robustness of the path between reactants.
    # ------------------------------------------------------------------
    if n_r >= 2:
        lnc_values = []
        for i in range(n_r):
            for j in range(i+1, n_r):
                lnc = safe(nx.connectivity.local_node_connectivity,
                           G_undir, reactants[i], reactants[j],
                           default=np.nan)
                if not np.isnan(lnc):
                    lnc_values.append(lnc)
        props['reactant_local_connectivity_mean'] = nanmean(lnc_values)
    else:
        props['reactant_local_connectivity_mean'] = np.nan

    # ------------------------------------------------------------------
    # Steiner tree size connecting all reactant nodes.
    # The Steiner tree is the minimum subgraph (in terms of edges/nodes)
    # that spans all reactants.  A smaller Steiner tree means the reactants
    # are more tightly clustered in the network.
    # Only meaningful if n_r >= 2.
    # ------------------------------------------------------------------
    if n_r >= 2:
        st = safe(nx.approximation.steiner_tree,
                  G_undir, reactants, default=None)
        if st is not None:
            props['steiner_tree_nodes'] = st.number_of_nodes()
            props['steiner_tree_edges'] = st.number_of_edges()
        else:
            props['steiner_tree_nodes'] = np.nan
            props['steiner_tree_edges'] = np.nan
    else:
        props['steiner_tree_nodes'] = np.nan
        props['steiner_tree_edges'] = np.nan

    # ------------------------------------------------------------------
    # Burt's structural constraint on reactant nodes.
    # Low constraint = reactant has many non-redundant connections
    # (structural hole) = potential to bridge different parts of network.
    # ------------------------------------------------------------------
    constr = safe(nx.constraint, G_undir, nodes=reactants, default={})
    if constr:
        props['reactant_constraint_mean'] = nanmean(list(constr.values()))
    else:
        props['reactant_constraint_mean'] = np.nan

    # ------------------------------------------------------------------
    # Effective size of reactant nodes' ego networks.
    # Measures how non-redundant each reactant's connections are.
    # ------------------------------------------------------------------
    eff_size = safe(nx.effective_size, G_undir, nodes=reactants, default={})
    if eff_size:
        props['reactant_effective_size_mean'] = nanmean(list(eff_size.values()))
    else:
        props['reactant_effective_size_mean'] = np.nan

    # ------------------------------------------------------------------
    # Maximum flow from the reactant set to the non-reactant set.
    # We create a super-source connected to all reactants and a
    # super-sink connected to all non-reactant species, then compute
    # max flow.  High max flow = reactants can push material to many
    # non-reactant species through many independent paths.
    # ------------------------------------------------------------------
    try:
        # Build a flow graph: directed, capacity = abs(stoich_coeff) or 1
        # We add super_source -> each reactant and each non-reactant -> super_sink
        G_flow = nx.DiGraph()
        for u, v, data in G_undir.edges(data=True):
            w = abs(data.get('stoich_coeff', data.get('weight', 1))) or 1
            G_flow.add_edge(u, v, capacity=float(w))
            G_flow.add_edge(v, u, capacity=float(w))
        super_source = '__source__'
        super_sink   = '__sink__'
        for r in reactants:
            G_flow.add_edge(super_source, r, capacity=1e9)
        for s in non_reactants:
            G_flow.add_edge(s, super_sink, capacity=1e9)
        mfv = nx.maximum_flow_value(G_flow, super_source, super_sink)
        props['max_flow_reactants_to_nonreactants'] = float(mfv)
    except Exception:
        props['max_flow_reactants_to_nonreactants'] = np.nan

    return props


# =============================================================================
# Process one network
# =============================================================================

def process_network(gml_path, meta_path, crns_path):
    """
    Compute all graph properties for one network.
    Returns a dict or None on failure.
    """

    # ------------------------------------------------------------------
    # Load GML
    # ------------------------------------------------------------------
    try:
        G_bipartite = nx.read_gml(gml_path)
    except Exception as e:
        print(f"  ERROR reading GML {gml_path}: {e}", file=sys.stderr)
        return None

    species, reactions, G_undir, G_dir, G_species = prepare_graphs(G_bipartite)

    # ------------------------------------------------------------------
    # Load metadata and CRN records
    # ------------------------------------------------------------------
    try:
        meta      = pd.read_parquet(meta_path).iloc[0]
        conc_grid = bytes_to_array(meta['conc_grid'])
    except Exception as e:
        print(f"  ERROR reading meta {meta_path}: {e}", file=sys.stderr)
        return None

    try:
        crns_df = pd.read_parquet(crns_path)
    except Exception as e:
        print(f"  ERROR reading crns {crns_path}: {e}", file=sys.stderr)
        return None

    if len(crns_df) == 0:
        return None

    # ------------------------------------------------------------------
    # Whole-graph properties
    # ------------------------------------------------------------------
    whole = compute_whole_graph_properties(
        G_undir, G_dir, G_species, species, reactions)

    # ------------------------------------------------------------------
    # Reactant-dependent properties: one dict per unique reactant combo,
    # then averaged across combos.
    # ------------------------------------------------------------------
    # Get the unique reactant combinations present in the data
    unique_reactant_combos = crns_df['reactants'].apply(
        lambda r: tuple(list(r))
    ).unique()

    all_reactant_props = []
    for reactant_tuple in unique_reactant_combos:
        rp = compute_reactant_properties(
            G_undir, G_dir, species, list(reactant_tuple))
        all_reactant_props.append(rp)

    # Average each scalar across all reactant combinations
    # so we get one row per network
    if all_reactant_props:
        rp_df = pd.DataFrame(all_reactant_props)
        reactant_averaged = {
            col: float(np.nanmean(rp_df[col]))
            for col in rp_df.columns
        }
    else:
        reactant_averaged = {}

    # ------------------------------------------------------------------
    # Merge and return
    # ------------------------------------------------------------------
    result = {}
    result.update(whole)
    result.update(reactant_averaged)
    return result


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Compute graph properties for all networks in gml_dir and '
            'write one CSV row per network for correlation analysis.'
        )
    )
    parser.add_argument('gml_dir',    type=str,
                        help='Directory containing *.gml files.')
    parser.add_argument('parquet_dir', type=str,
                        help='Directory containing *_meta.parquet and '
                             '*_crns.parquet files.')
    parser.add_argument('output_csv', type=str,
                        help='Output CSV path.')
    parser.add_argument('--suffix_meta', type=str, default='_meta.parquet')
    parser.add_argument('--suffix_crns', type=str, default='_crns.parquet')
    args = parser.parse_args()

    if not os.path.isdir(args.gml_dir):
        raise NotADirectoryError(f"GML directory not found: {args.gml_dir}")
    if not os.path.isdir(args.parquet_dir):
        raise NotADirectoryError(f"Parquet directory not found: {args.parquet_dir}")

    # Discover GML files
    gml_files = sorted(f for f in os.listdir(args.gml_dir)
                       if f.endswith('.gml'))
    if not gml_files:
        print(f"No .gml files found in {args.gml_dir}", file=sys.stderr)
        sys.exit(1)

    rows = []

    for gml_filename in gml_files:
        basename  = gml_filename[:-4]   # strip .gml
        gml_path  = os.path.join(args.gml_dir,    gml_filename)
        meta_path = os.path.join(args.parquet_dir, basename + args.suffix_meta)
        crns_path = os.path.join(args.parquet_dir, basename + args.suffix_crns)

        if not os.path.exists(meta_path) or not os.path.exists(crns_path):
            # No parquet data for this GML — skip silently
            continue

        result = process_network(gml_path, meta_path, crns_path)
        if result is None:
            continue

        row = {'basename': basename}
        row.update(result)
        rows.append(row)

    if not rows:
        print("No networks processed successfully.", file=sys.stderr)
        sys.exit(1)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.output_csv, index=False, float_format='%.6f')


if __name__ == '__main__':
    main()
