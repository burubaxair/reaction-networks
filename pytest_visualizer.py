import pytest
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from networkx.algorithms import bipartite
from unittest.mock import patch
from visualizer import plot_conc_time, draw_reaction_graph, print_graph

# ============================= Helper Classes and Fixtures =============================

class MockSol:
    """Mock solution object for testing plot_conc_time."""
    def __init__(self, t, y):
        self.t = t
        self.y = y

@pytest.fixture
def mock_show():
    """Mock plt.show to prevent actual display during tests."""
    with patch.object(plt, 'show'):
        yield

@pytest.fixture
def simple_bipartite_graph():
    """Create a simple bipartite graph for testing."""
    G = nx.Graph()
    G.add_node("R1", bipartite=0)
    G.add_node("A", bipartite=1)
    G.add_edge("R1", "A")
    return G

# ============================= Test plot_conc_time =============================

@pytest.mark.parametrize(
    "missing_attr, expected_error_msg, test_id",
    [
        ("t", "Solution object must have 't' and 'y' attributes", "missing_t"),
        ("y", "Solution object must have 't' and 'y' attributes", "missing_y"),
    ],
    ids=["missing_t", "missing_y"]
)
def test_plot_conc_time_missing_attr(mock_show, missing_attr, expected_error_msg, test_id):
    t = np.linspace(0, 10, 100)
    y = np.random.rand(2, 100)
    attrs = {"t": t, "y": y}
    del attrs[missing_attr]
    sol = type("MockSol", (object,), attrs)()
    with pytest.raises(AttributeError, match=expected_error_msg):
        plot_conc_time(sol, ["A", "B"], show=False)

# ============================= Test draw_reaction_graph =============================

@pytest.mark.parametrize(
    "graph_setup, expect_error, error_msg, test_id",
    [
        (
            lambda: (
                nx.Graph(),
                [
                    ("R1", {"bipartite": "reactions"}),
                    ("A", {"bipartite": "species"}),
                    ("B", {"bipartite": "species"}),
                    (("R1", "A", {"stoich_coeff": 1})),
                    (("R1", "B", {"stoich_coeff": -1}))
                ]
            ),
            False,
            None,
            "valid_graph"
        ),
        (
            lambda: (
                nx.Graph(),
                [("A", {"bipartite": "species"})]
            ),
            True,
            "No reactions",
            "no_reactions"
        ),
        (
            lambda: (nx.Graph(), []),
            True,
            "No reactions",
            "empty_graph"
        ),
    ],
    ids=["valid_graph", "no_reactions", "empty_graph"]
)
def test_draw_reaction_graph(mock_show, graph_setup, expect_error, error_msg, test_id):
    G, edges = graph_setup()
    for item in edges:
        if len(item) == 2:
            G.add_node(item[0], **item[1])
        else:
            G.add_edge(item[0], item[1], **item[2])
    if expect_error:
        with pytest.raises(ValueError, match=error_msg):
            draw_reaction_graph(G)
    else:
        draw_reaction_graph(G)

# ============================= Test print_graph =============================

def test_print_graph_simple(simple_bipartite_graph, capsys):
    print_graph(simple_bipartite_graph)
    captured = capsys.readouterr()
    assert "Graph Attributes: None" in captured.out, "Expected no graph attributes"
    assert "reactions: ['R1']" in captured.out, "Expected reactions set"
    assert "species: ['A']" in captured.out, "Expected species set"
    assert "(R1, A): No attributes" in captured.out, "Expected edge with no attributes"

@pytest.mark.parametrize(
    "graph_setup, expected_output, test_id",
    [
        (
            lambda: (
                nx.Graph(name="Test Network", description="A simple reaction network"),
                [
                    ("R1", {"bipartite": 0}),
                    ("A", {"bipartite": 1}),
                    (("R1", "A", {}))
                ]
            ),
            ["Graph Attributes:", "name: Test Network", "description: A simple reaction network"],
            "graph_attributes"
        ),
        (
            lambda: (
                nx.Graph(),
                [
                    ("R1", {"bipartite": 0}),
                    ("A", {"bipartite": 1}),
                    (("R1", "A", {"stoich_coeff": 1, "rate": 0.1}))
                ]
            ),
            ["(R1, A): 1, 0.1"],
            "edge_attributes"
        ),
        (
            lambda: (
                nx.Graph(),
                [
                    ("R1", {"bipartite": 0}),
                    ("R2", {"bipartite": 0}),
                    ("A", {"bipartite": 1}),
                    ("B", {"bipartite": 1}),
                    ("C", {"bipartite": 1}),
                    (("R1", "A", {"stoich_coeff": 1})),
                    (("R1", "B", {"stoich_coeff": 2})),
                    (("R2", "C", {"stoich_coeff": 3}))
                ]
            ),
            ["(R1, A): 1", "(R1, B): 2", "(R2, C): 3"],
            "multiple_edges_sorted"
        ),
    ],
    ids=["graph_attributes", "edge_attributes", "multiple_edges_sorted"]
)
def test_print_graph_attributes(capsys, graph_setup, expected_output, test_id):
    G, edges = graph_setup()
    for item in edges:
        if len(item) == 2:
            G.add_node(item[0], **item[1])
        else:
            G.add_edge(item[0], item[1], **item[2])
    print_graph(G)
    captured = capsys.readouterr()
    for expected in expected_output:
        assert expected in captured.out, f"Test {test_id}: Expected '{expected}' in output"

@pytest.mark.parametrize(
    "graph_setup, expected_error_msg, test_id",
    [
        (
            lambda: (nx.cycle_graph(3), []),
            "Warning: This graph is not bipartite!",
            "non_bipartite"
        ),
        (
            lambda: (nx.Graph(), []),
            "Error: Could not determine bipartite node sets:",
            "empty_graph"
        ),
    ],
    ids=["non_bipartite", "empty_graph"]
)
def test_print_graph_invalid(capsys, graph_setup, expected_error_msg, test_id):
    G, edges = graph_setup()
    for item in edges:
        if len(item) == 2:
            G.add_node(item[0], **item[1])
        else:
            G.add_edge(item[0], item[1], **item[2])
    print_graph(G)
    captured = capsys.readouterr()
    assert expected_error_msg in captured.out, f"Test {test_id}: Expected error message '{expected_error_msg}'"

@pytest.mark.parametrize(
    "graph_setup, expected_reactions, expected_species, test_id",
    [
        (
            lambda: (
                nx.Graph(),
                [
                    ("R1", {"type": "reactions"}),
                    ("A", {"type": "species"}),
                    (("R1", "A", {}))
                ]
            ),
            "['R1']",
            "['A']",
            "type_attribute"
        ),
        (
            lambda: (
                nx.Graph(),
                [
                    ("R1", {"role": "reactions"}),
                    ("A", {"role": "species"}),
                    (("R1", "A", {}))
                ]
            ),
            "['R1']",
            "['A']",
            "role_attribute"
        ),
    ],
    ids=["type_attribute", "role_attribute"]
)
def test_print_graph_fallback_attributes(capsys, graph_setup, expected_reactions, expected_species, test_id):
    G, edges = graph_setup()
    for item in edges:
        if len(item) == 2:
            G.add_node(item[0], **item[1])
        else:
            G.add_edge(item[0], item[1], **item[2])
    print_graph(G)
    captured = capsys.readouterr()
    assert f"reactions: {expected_reactions}" in captured.out, f"Test {test_id}: Expected reactions {expected_reactions}"
    assert f"species: {expected_species}" in captured.out, f"Test {test_id}: Expected species {expected_species}"

@pytest.mark.parametrize(
    "add_order, expected_reactions, test_id",
    [
        (
            ["R1", "A"],
            "['R1']",
            "R1_first"
        ),
        (
            ["A", "R1"],
            "['R1']",
            "A_first"
        ),
    ],
    ids=["R1_first", "A_first"]
)
def test_print_graph_bipartite_order(capsys, add_order, expected_reactions, test_id):
    G = nx.Graph()
    nodes = [("R1", {"bipartite": 0}), ("A", {"bipartite": 1})]
    for node_name in add_order:
        idx = 0 if node_name == "R1" else 1
        G.add_node(nodes[idx][0], **nodes[idx][1])
    G.add_edge("R1", "A")
    print_graph(G)
    captured = capsys.readouterr()
    assert f"reactions: {expected_reactions}" in captured.out, f"Test {test_id}: Expected reactions {expected_reactions}"
    assert "species: ['A']" in captured.out, f"Test {test_id}: Expected species ['A']"