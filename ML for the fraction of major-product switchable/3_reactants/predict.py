import joblib
import pandas as pd
import numpy as np

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

saved = joblib.load("CatBoost_top20_model.joblib")


graph_cols = ['n_species', 
                'n_reactions', 
                'rxn_species_ratio', 
                'edge_density', 
                'global_efficiency', 
                'diameter', 
                'radius', 
                'harmonic_diameter', 
                'avg_shortest_path', 
                'algebraic_connectivity', 
                'laplacian_lambda_max', 
                'laplacian_lambda_std', 
                'adjacency_spectral_radius', 
                'adjacency_spectral_std', 
                'n_bridges', 
                'species_degree_mean', 
                'species_degree_std', 
                'species_degree_max', 
                'reaction_degree_mean', 
                'reaction_degree_max', 
                'betweenness_mean_all', 
                'betweenness_mean_species', 
                'betweenness_std_species', 
                'closeness_mean_species', 
                'closeness_std_species', 
                'eccentricity_mean_species', 
                'eccentricity_std_species', 
                'pagerank_mean_species', 
                'pagerank_std_species', 
                'species_proj_density', 
                'species_proj_avg_clustering', 
                'mean_path_reactant_to_nonreactant', 
                'max_path_reactant_to_nonreactant', 
                'reactant_betweenness_mean', 
                'reactant_closeness_mean', 
                'reactant_pagerank_mean', 
                'reactant_eccentricity_mean', 
                'reactant_constraint_mean', 
                'reactant_effective_size_mean', 
                'max_flow_reactants_to_nonreactants']

el_graph_cols = ['n_types_present',
                'n_nonunit_rxns',
                'n_dnu_zero_rxns', 
                'sum_abs_dnu', 
                'n_coef_abs2', 
                'mean_abs_nu',
                'n_dnu_abs1', 'n_dnu_abs2plus',
                'n_rxn_shape_1_1','n_rxn_shape_1_2','n_rxn_shape_1_3','n_rxn_shape_2_2','n_rxn_shape_2_3','n_rxn_shape_3_3',
                'mean_rxn_order',
                'n_rxn_order_ge3',
                'type_entropy',
                'n_species_deg1','n_species_deg2','n_species_deg3plus',
                'n_species_nu2',
                'n_species_mixed_nu',
                'sum_nu_spread',
                'rxn_coupling_density', 'mean_rxn_neighbours',
                'stoich_rank','n_conservation_laws',
                'n_complexes','n_linkage_classes',
                'stoich_density', 'stoich_log10_cond',
                'sub_n_rxn_touched','sub_n_rxn_active0',
                'sub_n_coef_abs2plus','sub_mean_abs_nu','sub_n_mixed_nu','sub_mean_degree','sub_min_degree','sub_max_degree',
              ]

feature_labels = [
    "Number of substances",
    "Number of reactions",
    "Ratio of reaction nodes to substance nodes",
    "Edge density",
    "Global efficiency",
    "Graph diameter",
    "Graph radius",
    "Harmonic diameter",
    "Average shortest path",
    "Algebraic connectivity",
    "Largest Laplacian eigenvalue",
    "Spread of the Laplacian eigenvalue distribution",
    "Adjacency spectral radius",
    "Standard deviation of the real parts of the adjacency eigenvalues",
    "Number of bridges",
    "Mean degree of substances",
    "Standard deviation of substances' degrees",
    "Maximal degree of substances",
    "Mean degree of reactions",
    "Maximal degree of reactions",
    "Mean betweenness centrality over all nodes (reactions and substances)",
    "Mean betweenness centrality over substance nodes",
    "Standard deviation of betweenness centralities over substance nodes",
    "Mean closeness centrality from each substance to all other nodes",
    "Standard deviation of closeness centrality at each substance",
    "Mean eccentricity over substance nodes",
    "Standard deviation of eccentricities over substance nodes",
    "Mean pagerank over substance nodes",
    "Standard deviation of pageranks over substance nodes",
    "Density of substance-substance projections",
    "Mean local clustering coefficient of substance-substance projections",
    "Mean path length between substrate and non-substrate",
    "Maximal path length between substrate and non-substrate",
    "Mean betweenness centralities among substrates",
    "Mean closeness centrality among substrates",
    "Mean pagerank among substrates",
    "Mean eccentricity among substrates",
    "Burt's structural constraint among substrates",
    "Mean number of non-redundant contacts in each substrate's neighbourhood",
    "Maximal flow from substrates to non-substrates",
'Number of distinct elementary reaction types', # 'Number of elementary reaction types',
                  'Reactions with non-unit stoichiometry', #r'Reactions having any $|a_{ij}|=2$',
                  'Molecule-number-conserving reactions', # r'Reactions with $\sum_ja_{ij}$ = 0', 
                  'Total molecule-number change', # r'$\sum_i\left|\sum_ja_{ij}\right|$', 
                  'Stoichiometric coefficients of magnitude two', # r'Edges with $|a_{ij}|=2$', 
                  'Mean absolute stoichiometric coefficient', # r'Mean $(|a_{ij}|)$',
                  r'Reactions with $\left|\sum_ja_{ij}\right|=1$', r'Reactions with $\left|\sum_ja_{ij}\right|=2$',
                  r'Number of $1 \leftrightarrow 1$ reactions',
                  r'Number of $1 \leftrightarrow 2$ reactions',
                  r'Number of $1 \leftrightarrow 3$ reactions',
                  r'Number of $2 \leftrightarrow 2$ reactions',
                  r'Number of $2 \leftrightarrow 3$ reactions',
                  r'Number of $3 \leftrightarrow 3$ reactions',
                  'Mean reaction order', # 'Mean mass-action order of a reaction',
                  'High-order reactions', #'Number of reactions with mass-action order = 3',
                  'Shannon entropy of the reaction-type distribution (nats)', #'Reaction type entropy (nats)',
                  'Species participating in 1 reaction',
                  'Species participating in 2 reactions',
                  'Species participating in more than 2 reactions',
                  'Species with a coefficient of magnitude two', # r'Species appearing with $|a_{ij}|=2$ in some reaction',
                  'Species with unequal stoichiometry', # 'Unequal stoichiometry of the same species\nacross competing pathways',
                  'Stoichiometric spread', # r'Sum over species of $(\max|a_{ij}|-\min|a_{ij}|$)',
                  'Reaction coupling density', # r'Fraction of reaction pairs sharing $\geq 1$ species', 
                  'Mean number of coupled reactions', #'Mean number of other reactions sharing a species',
                  'Rank of the stoichiometric matrix',
                  'Number of conservation laws',
                  'Number of complexes',
                  'Number of linkage classes',
                  'Stoichiometric density', 
                  'Condition number of the stoichiometric matrix', # r'$\log_{10}$ of largest / smallest non-zero singular value'+'\nof stoichiometric matrix',
                  'Reactions touched by a substrate',
                  'Reactions active at the start', # r'Reactions active at $t=0$',
                  r'Substrate-reaction edges with $|a_{ij}|=2$',
                  'Mean substrate stoichiometric coefficient', # r'Mean $|a_{ij}|$ over substrate edges',
                  'Substrates with unequal stoichiometry', # r'Substrates entering with different $|a_{ij}|$'+'\nin different reactions',
                  'Mean reactions per substrate',
                  'Min reactions per substrate',
                  'Max reactions per substrate',
]

feature_dict = dict(zip(graph_cols + el_graph_cols, feature_labels))

model = saved["model"]
features = saved["features"]
target = saved["target"]

print(f"Model: {model}","\n")

print(f"Features: ", "\n")
for feature in features:
    print(f"{feature_dict[feature]} ({feature})")
print()

print(f"Target: {target}", "\n")


# Example values -- replace these with actual calculated descriptors
network = {
    "rxn_species_ratio": 0.5,
    "n_conservation_laws": 6,
    "n_rxn_shape_1_2": 3,
    "n_rxn_shape_1_1": 1,
    "n_rxn_shape_1_3": 1,
    "sub_n_rxn_active0": 2.5,
    "n_rxn_shape_2_2": 2,
    "algebraic_connectivity": 0.75,
    "stoich_log10_cond": 0.8,
    "n_dnu_abs2plus": 1,
    "species_proj_avg_clustering": 0.85,
    "reactant_pagerank_mean": 0.08,
    "sub_n_rxn_touched": 5,
    "betweenness_std_species": 0.08,
    "pagerank_std_species": 0.04,
    "reactant_constraint_mean": 0.35,
    "species_degree_mean": 2.4,
    "n_linkage_classes": 3,
    "n_complexes": 6,
    "n_species_nu2": 4
}

X = pd.DataFrame([network])[features]

prediction = model.predict(X)

print(f"Predicted {saved['target']}: {prediction[0]:.5f}")