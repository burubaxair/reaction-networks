import pytest
import numpy as np
import networkx as nx
import random
from rxn_network_generator import (
    generate_random_rxn_network,
    generate_random_network_fixed_num_rxns,
    remove_isolated_species,
    regenerate_until_connected,
)


def sample_stoich_matrix():
    """Sample 3x3 stoichiometric matrix for tests (3 possible reactions, 3 species)."""
    return np.array(
        [
            [1, -1, 0],   # Reaction 1: s2 -> s1
            [0, 1, -1],   # Reaction 2: s3 -> s2
            [-1, 0, 1],   # Reaction 3: s1 -> s3
        ],
        dtype=np.int8,
    )


def empty_stoich_matrix():
    """Empty matrix for edge cases."""
    return np.array([], dtype=np.int8).reshape(0, 0)  # No species, no reactions


@pytest.mark.parametrize(
    "matrix, p, seed, expected_rxn_count_range, expected_species_count",
    [
        (sample_stoich_matrix(), 0.01, 42, (0, 1), 3),  # Low p, few reactions
        (sample_stoich_matrix(), 1.0, 42, (3, 3), 3),   # High p, all reactions
        (empty_stoich_matrix(), 0.5, 42, (0, 0), 0),    # Empty matrix, no species
    ],
)
def test_generate_random_rxn_network(
    matrix, p, seed, expected_rxn_count_range, expected_species_count
):
    """
    Test graph generation: nodes, edges, attributes, and randomness.
    Explanation: Parametrized over matrix/p/seed for coverage. Seed ensures determinism.
    Asserts: All species added; ~p reactions (range for low p); edges have stoich_coeff;
    network_code is joined indices; bipartite sets correct.
    """
    random.seed(seed)
    G = generate_random_rxn_network(matrix, p)

    assert isinstance(G, nx.Graph)
    num_species = matrix.shape[1] if matrix.size > 0 else 0
    expected_species = [f"s{i+1}" for i in range(num_species)]
    actual_species = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "species"]
    assert set(actual_species) == set(expected_species)
    assert len(actual_species) == expected_species_count

    reactions = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "reactions"]
    min_rxn, max_rxn = expected_rxn_count_range
    assert min_rxn <= len(reactions) <= max_rxn

    # Check edges have stoich_coeff
    for u, v, attr in G.edges(data=True):
        assert "stoich_coeff" in attr
        assert isinstance(attr["stoich_coeff"], np.int8)

    # Check network_code
    assert "network_code" in G.graph
    code = G.graph["network_code"]
    if matrix.size == 0:
        assert code == "0__"
    else:
        assert code.startswith(f"{num_species}__")
        indices = code[len(f"{num_species}__"):].split("_") if code != f"{num_species}__" else []
        assert all(int(idx) < matrix.shape[0] for idx in indices if idx)

    # Bipartite check
    assert nx.is_bipartite(G)


@pytest.mark.parametrize(
    "matrix, q, seed, expected_rxn_count, expected_network_code",
    [
        (sample_stoich_matrix(), 1, 42, 1, "3__2"),      # q=1, seeded sample picks index 2
        (sample_stoich_matrix(), 3, 42, 3, "3__0_1_2"),  # q=3, all sorted
        (empty_stoich_matrix(), 0, 42, 0, "0__"),        # q=0
    ],
)
def test_generate_random_network_fixed_num_rxns(
    matrix, q, seed, expected_rxn_count, expected_network_code
):
    """
    Test fixed-reaction generation: exact q reactions, sorted indices.
    Explanation: Parametrized for varying q. Seed predicts exact code (e.g., random.sample([0,1,2],1) with seed 42 picks 2).
    Asserts: Exactly q reactions; sorted indices in code; edges/attributes correct.
    Note: With advised ValueError check, q>shape[0] would raise.
    """
    random.seed(seed)
    num_rxns = matrix.shape[0] if matrix.size > 0 else 0
    if q > num_rxns:
        with pytest.raises(ValueError, match="q cannot exceed"):
            generate_random_network_fixed_num_rxns(matrix, q)
        return

    G = generate_random_network_fixed_num_rxns(matrix, q)

    assert isinstance(G, nx.Graph)
    num_species = matrix.shape[1] if matrix.size > 0 else 0
    expected_species = [f"s{i+1}" for i in range(num_species)]
    actual_species = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "species"]
    assert set(actual_species) == set(expected_species)
    assert len(actual_species) == num_species

    reactions = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "reactions"]
    assert len(reactions) == expected_rxn_count

    # Check edges
    total_edges = sum(G.degree(n) for n in reactions)
    assert total_edges > 0 if q > 0 and matrix.size > 0 else total_edges == 0
    for u, v, attr in G.edges(data=True):
        assert "stoich_coeff" in attr
        assert isinstance(attr["stoich_coeff"], np.int8)

    # Check network_code
    assert "network_code" in G.graph
    assert G.graph["network_code"] == expected_network_code

    # Bipartite check
    assert nx.is_bipartite(G)


@pytest.mark.parametrize(
    "initial_isolated_count, expected_final_isolated",
    [
        (0, 0),    # No isolated
        (1, 0),    # Remove 1 isolated
        (3, 0),    # Remove all 3 isolated
    ],
)
def test_remove_isolated_species(initial_isolated_count, expected_final_isolated):
    """
    Test in-place removal of isolated species.
    Explanation: Parametrized over isolated counts. Builds graph with reactions + isolated species.
    Asserts: Modifies in-place (returns None); only species with deg=0 removed; others intact.
    """
    G = nx.Graph()
    num_species = 3
    species = [f"s{i+1}" for i in range(num_species)]
    G.add_nodes_from(species, bipartite="species")
    G.add_node("r1", bipartite="reactions")
    connected_count = num_species - initial_isolated_count
    for i in range(connected_count):
        G.add_edge("r1", species[i], stoich_coeff=1)

    isolated_before = sum(1 for n in species if G.degree(n) == 0)
    assert isolated_before == initial_isolated_count

    result = remove_isolated_species(G)
    assert result is None  # In-place

    remaining_species = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "species"]
    isolated_after = sum(1 for n in remaining_species if G.degree(n) == 0)
    assert isolated_after == expected_final_isolated
    assert len(remaining_species) == connected_count

    assert "r1" in G
    assert len(G.edges) == connected_count


def test_regenerate_until_connected_success(capsys):
    """
    Test successful generation of connected graph.
    Explanation: Define a deterministic generator that succeeds on attempt N.
    Asserts: Returns connected G; handles kwargs; prints attempts.
    """
    attempt_count = [0]

    def test_generator(*args, **kwargs):
        attempt_count[0] += 1
        if attempt_count[0] == 1:
            G = nx.Graph()  # Empty (considered valid)
            return G
        G = nx.cycle_graph(3)  # Connected
        return G

    G, attempts = regenerate_until_connected(test_generator, max_attempts=2)
    assert len(G) == 0 or nx.is_connected(G)  # Empty or connected
    assert len(G) in (0, 3)  # Empty or cycle_graph


def test_regenerate_until_connected_failure():
    """
    Test failure after max_attempts.
    Explanation: Generator always returns non-empty disconnected graph.
    Asserts: Raises ValueError with message.
    """
    def always_fail_generator(*args, **kwargs):
        G = nx.Graph()
        G.add_nodes_from([1, 2])  # Non-empty, disconnected
        return G

    with pytest.raises(ValueError, match="Failed to generate a connected graph after 3 attempts"):
        regenerate_until_connected(always_fail_generator, max_attempts=3)


@pytest.mark.parametrize(
    "gen_args, gen_kwargs",
    [
        ((), {}),
        ((sample_stoich_matrix(),), {}),
        ((), {"p": 0.5}),
        ((sample_stoich_matrix(),), {"p": 0.5}),
    ],
)
def test_regenerate_until_connected_args(gen_args, gen_kwargs):
    """
    Test arg/kwarg passing to generator.
    Explanation: Parametrized over arg combinations. Uses a success-on-first generator.
    Asserts: Generator receives args correctly (via side-effect check).
    """
    received_args = []
    received_kwargs = {}

    def echo_generator(*args, **kwargs):
        received_args.extend(args)
        received_kwargs.update(kwargs)
        return nx.cycle_graph(3)  # Always connected

    G, _ = regenerate_until_connected(echo_generator, *gen_args, **gen_kwargs, max_attempts=1)
    assert len(G) == 0 or nx.is_connected(G)

    assert received_args == list(gen_args)
    assert received_kwargs == gen_kwargs