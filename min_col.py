import pandas as pd

# in_file = 'hysw2r34.csv'
# out_file = 'hysw2r34min.csv'
# out_file = 'hysw2r34min4.csv'
# out_file = 'hysw2r34_6__109_184.csv'

# in_file = 'hysw2r.csv'
# out_file = 'hysw2rs6r2.csv'

in_file = 'hysw1r34.csv'
out_file = 'hysw1r34min3.csv'

df = pd.read_csv(in_file)

# df_min = df[(df['n_species'] == df['n_species'].min()) & (df['n_reactions'] == df['n_reactions'].min())]
# df_min = df[(df['n_species'] == 4) & (df['n_reactions'] == df['n_reactions'].min()) & (df['switchability_degree'] >= 1.5)  & (df['switchability_degree'] <= 1001)]
# df_min = df[(df['filebase'] == '6__109_184') & (df['switchability_degree'] >= 1.5)  & (df['switchability_degree'] <= 1001)]

# df_min = df[(df['n_species'] == 6) & (df['n_reactions'] == 2)]

df_min = df[(df['n_species'] == 3) & (df['switchability_degree'] >= 1.5)  & (df['switchability_degree'] <= 1001)]

df_min.to_csv(out_file, index=False)