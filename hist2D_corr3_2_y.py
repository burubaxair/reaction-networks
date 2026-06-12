import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
# import pwlf
from scipy.stats import pearsonr
from sklearn.feature_selection import mutual_info_regression

file3 = "conc3r_a_switch_frac.csv"
file2 = "conc2r_a_switch_frac.csv"
file1 = "conc1r_a_switch_frac.csv"

df3 = pd.read_csv(file3)
df2 = pd.read_csv(file2)
df1 = pd.read_csv(file1)

print("df3", len(df3))
print("df2", len(df2))
print("df1", len(df1))
print()

df3 = df3[df3['frac_sw'] > 0]
df2 = df2[df2['frac_sw'] > 0]
df1 = df1[df1['frac_sw'] > 0]

print("Switchable")
print("df3", len(df3))
print("df2", len(df2))
print("df1", len(df1))
print()

df32 = pd.merge(df3[['filebase', 'frac_sw']], df2[['filebase', 'frac_sw']], on='filebase', suffixes=('_x', '_y'))
df21 = pd.merge(df2[['filebase', 'frac_sw']], df1[['filebase', 'frac_sw']], on='filebase', suffixes=('_x', '_y'))
df31 = pd.merge(df3[['filebase', 'frac_sw']], df1[['filebase', 'frac_sw']], on='filebase', suffixes=('_x', '_y'))

print("df32", len(df32))
print("df21", len(df21))
print("df31", len(df31))
print()

datasets = [df32, df21, df31]
labels = ['3 2', '2 1', '3 1']
xlabels = ['Fraction of switchable to total networks\nwith 3 substrates', 'Fraction of switchable to total networks\nwith 2 substrates', 'Fraction of switchable to total networks with\n3 substrates']
ylabels = ['Fraction of switchable to total\nnetworks with 2 substrates', 'Fraction of switchable to total\nnetworks with 1 substrate', 'Fraction of switchable to total\nnetworks with1 substrate']
letters = ['a', 'b', 'c']

fig, axes = plt.subplots(3, 1, figsize=(4, 9), constrained_layout=True)
# fig.get_layout_engine().set(h_pad=0.2)
fig.get_layout_engine().set()

cmap = 'Blues'
# cmap = 'YlGnBu'
# cmap = 'PuBu'

bins = 30
# gridsize = 10

for ax, df, lab, xlab, ylab, letter in zip(axes, datasets, labels, xlabels, ylabels, letters):

    x = df['frac_sw_x']
    y = df['frac_sw_y']
    # print("shapes", type(x), x.shape, type(y), y.shape)

    x_min = df['frac_sw_x'].min()
    x_max = df['frac_sw_x'].max()
    y_max = df['frac_sw_y'].max()

    # hb = ax.hexbin(x, y, gridsize=gridsize, cmap=cmap,   mincnt=1)
    im = ax.hist2d(x, y, bins=bins, cmap=cmap, density=True, cmin=1)

    # my_pwlf = pwlf.PiecewiseLinFit(df['frac_sw_x'], df['frac_sw_y'])
    # breaks  = my_pwlf.fit(2)                 # 2 pieces → 1 interior break
    # break_point = breaks[1]
    # print(f"Break-point found by pwlf: {break_point:.5f}")
    # x_pred = np.linspace(df['frac_sw_x'].min(), df['frac_sw_x'].max(), 1000)
    # y_pred = my_pwlf.predict(x_pred)
    # slopes = my_pwlf.slopes
    # print("Slopes of the two segments:", slopes)
    # r_squared = my_pwlf.r_squared()
    # print("R² =", r_squared)
    # ax.plot(x_pred, y_pred, '--', color='tab:red')

    print(lab)
    print('max:', x_max, y_max)

    coefficients = np.polyfit(x, y, 1)
    print('coefficients', coefficients)
    x_smooth = np.linspace(x_min, x_max, 200)
    y_fit = np.polyval(coefficients, x_smooth)
    ax.plot(x_smooth, y_fit, '--', color='tab:red')

    correlation, p_value = pearsonr(x, y)
    print(f"Number of common files: {len(df)}")

    # print(df.head())
    
    print(f"Pearson correlation coefficient: {correlation:.4f}")
    print(f"P-value: {p_value:.4f}")

    MI = mutual_info_regression(pd.DataFrame(x), pd.DataFrame(y).values.ravel())
    print("Mutual information: ", MI)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)
    # ax.set_xlim(0, x_max + 0.05)
    # ax.set_ylim(0, y_max + 0.05)
    ax.set_ylim(0, 0.8)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    # fig.colorbar(hb, ax=ax, label='Probability density')
    cbar = fig.colorbar(im[3], ax=ax, shrink=0.9)
    cbar.set_label('Probability density')


    ax.text(-0.35, 1.35, letter, transform=ax.transAxes,
        fontsize=14, fontweight='bold', va='top',
        bbox=dict(facecolor='white', edgecolor='none', pad=4))


plt.savefig('corr_321_hist2D_20260331_sq_y')
plt.show()



