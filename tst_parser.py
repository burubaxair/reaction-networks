from parser import reactions_to_string, string_to_reactions, reactions_to_graph, graph_to_reactions

rxn1 = {
    'reactants': {'A': 2, 'B': 1},
    'products': {'C': 1, 'D': 1},
    'k_forward': 0.1,
    'k_reverse': 0.05  # Reversible
}

rxn2 = {
    'reactants': {'C': 1},
    'products': {'E': 1},
    'k_forward': 0.2,
    'k_reverse': 0.0   # Irreversible
}

reaction_list = [rxn1, rxn2]

# Convert to string
reaction_strings = reactions_to_string(reaction_list)
print("Reaction Strings:")
for i, s in enumerate(reaction_strings, 1):
    print(f"Reaction {i}: {s}")

# Convert back to reactions
parsed_reactions = string_to_reactions(reaction_strings)
print("\nParsed Reactions from Strings:")
for i, rxn in enumerate(parsed_reactions, 1):
    print(f"Reaction {i}: {rxn}")

# To graph
G = reactions_to_graph(reaction_list)

# Print graph summary
print("\nReactions:")
for node, attrs in G.nodes(data=True):
    if attrs['bipartite'] == 'reaction':
        print(f"{node}: {attrs}")

print("\nSpecies:")
for node, attrs in G.nodes(data=True):
    if attrs['bipartite'] == 'species':
        print(f"{node}: {attrs}")

print("\nEdges:")
for u, v, attrs in G.edges(data=True):
    print(f"{u} -> {v}: {attrs}")

# Convert back to reactions
print("\nReconstructed Reactions:")
reconstructed = graph_to_reactions(G)
for i, rxn in enumerate(reconstructed, 1):
    print(f"Reaction {i}: {rxn}")