import pandas as pd

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)       # Prevents line-wrapping in Sublime's output panel
pd.set_option('display.max_colwidth', None) # Prevents long text inside cells from truncating


# df = pd.read_csv('elementary_graph_composition_all.csv')

# df = pd.read_csv('olafcsv/conc1r_a_elementary_graph_composition.csv')
# df = pd.read_csv('olafcsv/conc2r_a_elementary_graph_composition.csv')
df = pd.read_csv('olafcsv/conc3r_a_elementary_graph_composition.csv')

cols_to_sum = [f'n_{chr(c)}' for c in range(ord('b'), ord('p') + 1)]

total_rows = df.shape[0]
sums = df[cols_to_sum].sum()

pct_of_total = 100 * sums / sums.sum()

summary_df = pd.DataFrame({
    'sum': sums,
    'pct_of_total': pct_of_total.round(2)
})

print(summary_df,'\n')
print(summary_df.sum(), '\n')

counts_df = pd.DataFrame({
    'count': df['n_types_present'].value_counts(),
    'percentage': (df['n_types_present'].value_counts(normalize=True) * 100).round(3)
}).sort_index()

print(counts_df,'\n')

range_cols = ['n_nonunit_rxns',
              'n_dnu_zero_rxns', 
              'sum_abs_dnu', 'max_abs_dnu', 
              'n_coef_abs1', 'n_coef_abs2', 'n_coef_abs3plus',
              'sum_abs_nu','max_abs_nu','mean_abs_nu',
              'n_dnu_abs1', 'n_dnu_abs2plus',
              'n_rxn_shape_1_1','n_rxn_shape_1_2','n_rxn_shape_1_3','n_rxn_shape_2_2','n_rxn_shape_2_3','n_rxn_shape_3_3','n_rxn_shape_other', 
              'max_rxn_order','mean_rxn_order','n_rxn_order_ge3',
              'type_entropy',
              'n_species_deg0','n_species_deg1','n_species_deg2','n_species_deg3plus','max_species_degree','mean_species_degree',
              'n_species_nu2','n_species_mixed_nu','sum_nu_spread',
              'n_components',
              'rxn_coupling_density', 'mean_rxn_neighbours',
              'stoich_rank','n_conservation_laws','n_independent_cycles','n_rxns_in_cycles',
              'n_complexes','n_linkage_classes','deficiency',
              'is_conservative',
              'stoich_density', 'stoich_log10_cond',
              'sub_n_sets','sub_frac_sets_present',
              'sub_n_rxn_touched','sub_n_rxn_active0',
              'sub_act0_b','sub_act0_c','sub_act0_d','sub_act0_e','sub_act0_f','sub_act0_g','sub_act0_h','sub_act0_i','sub_act0_j','sub_act0_k','sub_act0_l','sub_act0_m','sub_act0_n','sub_act0_o','sub_act0_p',
              'sub_closure_n_species','sub_closure_n_rxn','sub_closure_depth',
              'sub_reach_b','sub_reach_c','sub_reach_d','sub_reach_e','sub_reach_f','sub_reach_g','sub_reach_h','sub_reach_i','sub_reach_j','sub_reach_k','sub_reach_l','sub_reach_m','sub_reach_n','sub_reach_o','sub_reach_p',
              'sub_n_species_synergy','sub_n_rxn_synergy',
              'sub_n_edges','sub_n_coef_abs1','sub_n_coef_abs2plus','sub_mean_abs_nu','sub_n_mixed_nu','sub_mean_degree','sub_min_degree','sub_max_degree','sub_n_rxn_multi','sub_n_pairs_coupled',
              'sub_n_components'
              ]

min_max_df = df[range_cols].agg(['min', 'max']).T

print(min_max_df)

