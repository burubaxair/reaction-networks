import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression

pd.set_option('display.max_colwidth', None)

# input_csv_file = 'conc1r_a_switch_frac_graph_props.csv'
# input_csv_file = 'conc2r_a_switch_frac_graph_props.csv'
input_csv_file = 'conc3r_a_switch_frac_graph_props.csv'
df  = pd.read_csv(input_csv_file)

column_list = df.columns.tolist()
# print(column_list)


feature_cols = ['n_species', 'n_reactions', 'rxn_species_ratio', 'edge_density', 'global_efficiency', 'diameter', 'radius', 'harmonic_diameter', 
                          'avg_shortest_path', 'algebraic_connectivity', 'laplacian_lambda_max', 'laplacian_lambda_std', 'adjacency_spectral_radius', 'adjacency_spectral_std', 
                          'n_bridges', 'species_degree_mean', 'species_degree_std', 'species_degree_max', 'reaction_degree_mean', 'reaction_degree_max', 'betweenness_mean_all', 
                          'betweenness_mean_species', 'betweenness_std_species', 'closeness_mean_species', 'closeness_std_species', 'eccentricity_mean_species', 
                          'eccentricity_std_species', 'pagerank_mean_species', 'pagerank_std_species', 'species_proj_density', 'species_proj_avg_clustering', 
                          'mean_path_reactant_to_nonreactant', 'max_path_reactant_to_nonreactant', 'reactant_betweenness_mean', 'reactant_closeness_mean', 'reactant_pagerank_mean', 
                          'reactant_eccentricity_mean', 'reactant_constraint_mean', 'reactant_effective_size_mean', 'max_flow_reactants_to_nonreactants']
target_cols = ['frac_sw']


# for feature in feature_cols:
#     for target in target_cols:
#         print(f"{feature}\t{target}\t{df[feature].corr(df[target]):.2f}, {mutual_info_regression(df[[feature]], df[target])[0]:.2f}")


import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.scatter(df['reactant_pagerank_mean'], df['frac_sw'], alpha=0.5)
plt.ylabel('frac_sw')
plt.show()
