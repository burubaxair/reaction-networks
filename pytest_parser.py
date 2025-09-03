import pytest
import networkx as nx
from parser import reactions_to_string, string_to_reactions, reactions_to_graph, graph_to_reactions

# ================================= Test reactions_to_string =================================

@pytest.mark.parametrize(
    "reaction_list, expected",
    [
        # Test case: Reversible reaction
        (
            [
                {
                    'reactants': {'A': 1, 'B': 1},
                    'products': {'C': 2},
                    'k_forward': 2.0,
                    'k_reverse': 1.0
                }
            ],
            ["A + B <=> 2C, k_forward = 2.0, k_reverse = 1.0"]
        ),
        # Test case: Irreversible reaction
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ],
            ["A -> B, k_forward = 1.0"]
        ),
        # Test case: Multiple species with large coefficients
        (
            [
                {
                    'reactants': {'X': 3, 'Y': 2},
                    'products': {'Z': 4, 'W': 1},
                    'k_forward': 0.5,
                    'k_reverse': 0.1
                }
            ],
            ["3X + 2Y <=> W + 4Z, k_forward = 0.5, k_reverse = 0.1"]
        ),
        # Test case: Multiple reactions
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                },
                {
                    'reactants': {'B': 1},
                    'products': {'C': 1},
                    'k_forward': 2.0,
                    'k_reverse': 0.5
                }
            ],
            ["A -> B, k_forward = 1.0", "B <=> C, k_forward = 2.0, k_reverse = 0.5"]
        ),
        # Test case: Near threshold k_reverse
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0,
                    'k_reverse': 1.01e-10
                }
            ],
            ["A <=> B, k_forward = 1.0, k_reverse = 1.01e-10"]
        ),
        # Test case: Empty reaction list
        (
            [],
            []
        ),
        # Test case: Complex species names
        (
            [
                {
                    'reactants': {'H2O': 2, 'CO2': 1},
                    'products': {'C6H12O6': 1},
                    'k_forward': 0.01,
                    'k_reverse': 0.0
                }
            ],
            ["CO2 + 2H2O -> C6H12O6, k_forward = 0.01"]
        ),
        # Test case: Single species with zero coefficient
        (
            [
                {
                    'reactants': {'A': 0, 'B': 1},
                    'products': {'C': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ],
            ["B -> C, k_forward = 1.0"]
        ),
    ],
    ids=[
        "reversible",
        "irreversible",
        "large_coefficients",
        "multiple_reactions",
        "near_threshold_k_reverse",
        "empty_list",
        "complex_species",
        "zero_coefficient"
    ]
)

def test_reactions_to_string(reaction_list, expected):
    result = reactions_to_string(reaction_list)
    assert result == expected, f"Expected {expected}, got {result}"

@pytest.mark.parametrize(
    "reaction_list",
    [
        # Test case: Missing reactants
        (
            [
                {
                    'products': {'A': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: Missing products
        (
            [
                {
                    'reactants': {'A': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: Missing k_forward
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: Missing k_reverse
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0
                }
            ]
        ),
        # Test case: Missing multiple keys
        (
            [
                {
                    'reactants': {'A': 1}
                }
            ]
        ),

    ],
    ids=[
        "missing_reactants",
        "missing_products",
        "missing_k_forward",
        "missing_k_reverse",
        "missing_multiple_keys"
    ]
)
def test_reactions_to_string_missing_keys(reaction_list):
    with pytest.raises(ValueError, match=r"Reaction dictionary missing required keys: .*"):
        reactions_to_string(reaction_list)

@pytest.mark.parametrize(
    "reaction_list",
    [
        # Test case: Empty reactants
        (
            [
                {
                    'reactants': {},
                    'products': {'A': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: Empty products
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: Both empty
        (
            [
                {
                    'reactants': {},
                    'products': {},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
    ],
    ids=[
        "empty_reactants",
        "empty_products",
        "both_empty"
    ]
)
def test_reactions_to_string_empty_dicts(reaction_list):
    with pytest.raises(ValueError, match="Reactants and products cannot be empty"):
        reactions_to_string(reaction_list)

@pytest.mark.parametrize(
    "reaction_list",
    [
        # Test case: All reactant coefficients are 0
        (
            [
                {
                    'reactants': {'A': 0, 'B': 0},
                    'products': {'C': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: All product coefficients are 0
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'C': 0, 'D': 0},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: All coefficients are 0 in both
        (
            [
                {
                    'reactants': {'A': 0},
                    'products': {'C': 0},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
    ],
    ids=[
        "zero_reactant_coeffs",
        "zero_product_coeffs",
        "zero_both_coeffs"
    ]
)
def test_reactions_to_string_zero_coefficients(reaction_list):
    with pytest.raises(ValueError, match="Sum of stoichiometric coefficients must be greater than 0 for both reactants and products"):
        reactions_to_string(reaction_list)

# ================================= Test string_to_reactions =================================

@pytest.mark.parametrize(
    "reaction_strings, expected",
    [
        # Test case: Reversible reaction
        (
            ["A + B <=> 2C, k_forward = 2.0, k_reverse = 1.0"],
            [
                {
                    'reactants': {'A': 1, 'B': 1},
                    'products': {'C': 2},
                    'k_forward': 2.0,
                    'k_reverse': 1.0
                }
            ]
        ),
        # Test case: Irreversible reaction
        (
            ["A -> B, k_forward = 1.0"],
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: Multiple species with large coefficients
        (
            ["3X + 2Y <=> W + 4Z, k_forward = 0.5, k_reverse = 0.1"],
            [
                {
                    'reactants': {'X': 3, 'Y': 2},
                    'products': {'W': 1, 'Z': 4},
                    'k_forward': 0.5,
                    'k_reverse': 0.1
                }
            ]
        ),
        # Test case: Multiple reactions
        (
            ["A -> B, k_forward = 1.0", "B <=> C, k_forward = 2.0, k_reverse = 0.5"],
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                },
                {
                    'reactants': {'B': 1},
                    'products': {'C': 1},
                    'k_forward': 2.0,
                    'k_reverse': 0.5
                }
            ]
        ),
        # Test case: Near threshold k_reverse
        (
            ["A <=> B, k_forward = 1.0, k_reverse = 1e-10"],
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0,
                    'k_reverse': 0.0
                }
            ]
        ),
        # Test case: Empty reaction list
        (
            [],
            []
        ),
        # Test case: Complex species names
        (
            ["2H2O + CO2 -> C6H12O6, k_forward = 0.01"],
            [
                {
                    'reactants': {'H2O': 2, 'CO2': 1},
                    'products': {'C6H12O6': 1},
                    'k_forward': 0.01,
                    'k_reverse': 0.0
                }
            ]
        ),
    ],
    ids=[
        "reversible",
        "irreversible",
        "large_coefficients",
        "multiple_reactions",
        "near_threshold_k_reverse",
        "empty_list",
        "complex_species"
    ]
)
def test_string_to_reactions_valid(reaction_strings, expected):
    result = string_to_reactions(reaction_strings)
    assert result == expected, f"Expected {expected}, got {result}"

@pytest.mark.parametrize(
    "reaction_strings, expected_error, expected_message",
    [
        # Test case: Missing arrow
        (
            ["A + B, k_forward = 1.0"],
            ValueError,
            "Invalid arrow in reaction string"
        ),
        # Test case: Invalid reactant term
        (
            ["2A + 3B# <=> C, k_forward = 1.0, k_reverse = 0.5"],
            ValueError,
            "Invalid reactant term"
        ),
        # Test case: Invalid product term
        (
            ["A <=> 2C#, k_forward = 1.0, k_reverse = 0.5"],
            ValueError,
            "Invalid product term"
        ),
        # Test case: Missing rate constants
        (
            ["A -> B"],
            ValueError,
            "Invalid reaction string"
        ),
        # Test case: Invalid rate constant format
        (
            ["A -> B, k_forward = abc"],
            ValueError,
            "could not convert string to float"
        ),
        # Test case: Missing k_forward in reversible reaction
        (
            ["A <=> B, k_reverse = 0.5"],
            ValueError,
            "Invalid reaction string"
        ),
        # Test case: Empty reactants (blank)
        (
            [" -> A, k_forward = 1.0"],
            ValueError,
            "Sum of stoichiometric coefficients must be greater than 0"
        ),
        # Test case: Empty products (blank)
        (
            ["A -> , k_forward = 1.0"],
            ValueError,
            "Sum of stoichiometric coefficients must be greater than 0"
        ),
        # Test case: Zero coefficient in reactants
        (
            ["0A -> B, k_forward = 1.0"],
            ValueError,
            "Stoichiometric coefficients must be positive integers"
        ),
        # Test case: Zero coefficient in products
        (
            ["A -> 0B, k_forward = 1.0"],
            ValueError,
            "Stoichiometric coefficients must be positive integers"
        ),
        # Test case: One of reactants missing
        (
            ["  + A -> B, k_forward = 1.0"],
            ValueError,
            "Invalid reactant term"
        ),
        # Test case: One of products missing
        (
            ["A -> B +  , k_forward = 1.0"],
            ValueError,
            "Invalid product term"
        ),
        # Test case: Two reactants missing
        (
            ["  +  -> B, k_forward = 1.0"],
            ValueError,
            "Invalid reactant term"
        ),
        # Test case: Two products missing
        (
            ["A ->  +  , k_forward = 1.0"],
            ValueError,
            "Invalid product term"
        ),
    ],
    ids=[
        "missing_arrow",
        "invalid_reactant_term",
        "invalid_product_term",
        "missing_rate_constants",
        "invalid_rate_format",
        "missing_k_forward_reversible",
        "empty_reactants_blank",
        "empty_products_blank",
        "zero_coeff_reactants",
        "zero_coeff_products",
        "missing_reacant",
        "missing_product",
        "missing_reacants",
        "missing_products"
    ]
)
def test_string_to_reactions_invalid(reaction_strings, expected_error, expected_message):
    with pytest.raises(expected_error, match=expected_message):
        string_to_reactions(reaction_strings)

# ================================= Test reactions_to_graph =================================

# def test_reactions_to_graph_reversible(sample_reaction):
#     G = reactions_to_graph(sample_reaction)
#     assert G.number_of_nodes() == 4, "Expected 4 nodes (A, B, C, rxn1)"
#     assert G.number_of_edges() == 6, "Expected 6 edges for reversible reaction"
#     assert G.nodes['rxn1']['bipartite'] == 'reaction'
#     assert G.nodes['A']['bipartite'] == 'species'
#     assert G.edges['A', 'rxn1']['stoich_coeff'] == 1
#     assert G.edges['B', 'rxn1']['stoich_coeff'] == 1
#     assert G.edges['C', 'rxn1']['stoich_coeff'] == 2
#     assert G.nodes['rxn1']['k_forward'] == 2.0
#     assert G.nodes['rxn1']['k_reverse'] == 1.0

# def test_reactions_to_graph_irreversible():
#     reaction = [
#         {
#             'reactants': {'A': 1},
#             'products': {'B': 1},
#             'k_forward': 1.0,
#             'k_reverse': 0.0
#         }
#     ]
#     G = reactions_to_graph(reaction)
#     assert G.number_of_nodes() == 3, "Expected 3 nodes (A, B, rxn1)"
#     assert G.number_of_edges() == 2, "Expected 2 edges for irreversible reaction"
#     assert G.edges['A', 'rxn1']['stoich_coeff'] == 1
#     assert ('B', 'rxn1') not in G.edges, "No reverse edges for irreversible reaction"

# def test_reactions_to_graph_custom_labels():
#     reaction = [
#         {
#             'reactants': {'A': 1},
#             'products': {'B': 1},
#             'k_forward': 1.0,
#             'k_reverse': 0.0
#         }
#     ]
#     G = reactions_to_graph(reaction, reaction_labels=['R1'])
#     assert 'R1' in G.nodes, "Expected reaction node labeled 'R1'"

# # ================================= Test graph_to_reactions =================================

# def test_graph_to_reactions_reversible(sample_reaction):
#     G = reactions_to_graph(sample_reaction)
#     result = graph_to_reactions(G)
#     assert result == sample_reaction, f"Expected {sample_reaction}, got {result}"

# def test_graph_to_reactions_irreversible():
#     reaction = [
#         {
#             'reactants': {'A': 1},
#             'products': {'B': 1},
#             'k_forward': 1.0,
#             'k_reverse': 0.0
#         }
#     ]
#     G = reactions_to_graph(reaction)
#     result = graph_to_reactions(G)
#     assert result == reaction, f"Expected {reaction}, got {result}"

# def test_graph_to_reactions_invalid_graph():
#     G = nx.DiGraph()
#     G.add_node('A', bipartite='species')  # No reaction nodes
#     with pytest.raises(ValueError, match="No reaction nodes found"):
#         graph_to_reactions(G)

# # Round-trip tests
# def test_round_trip_string(sample_reaction):
#     strings = reactions_to_string(sample_reaction)
#     result = string_to_reactions(strings)
#     assert result == sample_reaction, f"Round-trip failed: Expected {sample_reaction}, got {result}"

# def test_round_trip_graph(sample_reaction):
#     G = reactions_to_graph(sample_reaction)
#     result = graph_to_reactions(G)
#     assert result == sample_reaction, f"Round-trip failed: Expected {sample_reaction}, got {result}"