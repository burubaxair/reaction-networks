import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.ndimage import gaussian_filter1d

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

def load_npz(path):
    return np.load(path)["data"]


log_bins = np.logspace(np.log10(min_selratio), np.log10(max_selratio), num_bins + 1)
bin_centers = np.sqrt(log_bins[:-1] * log_bins[1:])   # geometric mean


plt.figure(figsize=(9, 6))

for i, (label, color, zorder) in enumerate(zip(labels, colors, zorders)):
    filename = f'conc{3-i}r_a_hy_switchdeg_all.npz'
    print(f'Loading data from {filename}... label={label}, color={color}')
    data = load_npz(filename)
    data = np.asarray(data)
    data = data[np.isfinite(data) & (data > 0)]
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
plt.savefig('sw_deg_hist_321_20260330.png', dpi=300, bbox_inches='tight')
plt.show()
