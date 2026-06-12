import pandas as pd 

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.ndimage import gaussian_filter1d

csv1 =    'conc1r_switch3_c.csv'
csv1_34 = 'conc1r34_switch3_c.csv'
csv2 =    'conc2r_switch3_c.csv'
csv2_34 = 'conc2r34_switch3_c.csv'
csv3 =    'conc3r_switch3_c.csv'
csv3_34 = 'conc3r34_switch3_c.csv'


def dfstat(df, df_label):
	print(df_label)
	print('CRNs:',df.shape[0])
	print('Switchable:', df['switchable'].sum())
	print('Switchable with high concs:', df['high_conc_switchable'].sum())
	print('Switchability degree calculated:', df[df['switchability_degree'].notna()].shape[0])
	


df1 = pd.concat((pd.read_csv(f) for f in (csv1, csv1_34)), ignore_index=True)
dfstat(df1, 'df1')
df2 = pd.concat((pd.read_csv(f) for f in (csv2, csv2_34)), ignore_index=True)
dfstat(df2, 'df2')
df3 = pd.concat((pd.read_csv(f) for f in (csv3, csv3_34)), ignore_index=True)
dfstat(df3, 'df3')

dfs = [df3, df2, df1]

mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.spines.top"]   = False

new_fontsize = 16  # Choose your desired font size in points
plt.rcParams['font.size'] = new_fontsize



labels = ['3 substrates', '2 substrates', '1 substrate']
colors = ['tab:blue', 'tab:orange', 'tab:green']
zorders = [3, 2, 1]

num_bins=350
min_selratio = 1e-5
max_selratio = 1e3
sigma_smooth = 1.0

log_bins = np.logspace(np.log10(min_selratio), np.log10(max_selratio), num_bins + 1)
bin_centers = np.sqrt(log_bins[:-1] * log_bins[1:])   # geometric mean

plt.figure(figsize=(9, 6))

for i, (df, label, color, zorder) in enumerate(zip(dfs, labels, colors, zorders)):

	df_sw = df[df['switchability_degree'].notna()]
	data = df['switchability_degree'].to_numpy()
	data = data - 1.0
	data_filtered = data[(data >= min_selratio) & (data <= max_selratio)]

	hist, bin_edges = np.histogram(data_filtered, bins=log_bins, density=True)
	hist_smooth = gaussian_filter1d(hist, sigma=sigma_smooth)
	hist_smooth[hist_smooth == 0] = np.nan
	plt.stairs(hist_smooth, bin_edges,
	           label=label,
	           color=color,
	           linewidth=2,
	           fill=False, baseline=None, alpha=0.7,
	           zorder=zorder)
	plt.xscale('log')
	plt.yscale('log')


plt.xlabel('Switching degree, $S-1$')
plt.ylabel('Probability density')
plt.legend(loc='lower left')
plt.grid(False)
plt.xlim(min_selratio, max_selratio)
plt.tight_layout()
# plt.savefig('sw_deg_hist_321_20260330.png', dpi=300, bbox_inches='tight')
plt.show()