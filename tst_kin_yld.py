from integrator import graph2ode, solve_ode_system, create_ode_system
from visualizer import print_graph
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os
from analysis import stoichiometries
import re
import sys
from scipy.optimize import linprog

import matplotlib as mpl

mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.spines.top"] = False

new_fontsize = 16  # Choose your desired font size in points
plt.rcParams['font.size'] = new_fontsize

# ----------------------------------------------------------------------------

def conc_str2dict(conc_str):
	conc_parts = conc_str.split(',')
	return dict(zip(conc_parts[0::2], map(float, conc_parts[1::2])))


def k_str2dict(k_str):
	data = k_str.split(',')
	return {data[i]: (float(data[i+1]), float(data[i+2])) for i in range(0, len(data), 3)}


def subscript_text(text):
    """Convert common labels to nice LaTeX with capital S and subscript numbers"""
    text = str(text)
    
    # Rule 1: s1, S1, s10, S10, s123 → $S_{1}$, $S_{10}$, $S_{123}$
    # text = re.sub(r'\b[sS](\d+)\b', lambda m: f'$S_{{{m.group(1)}}}$', text)
    text = re.sub(r'\b[sS](\d+)\b', lambda m: f'$s_{{{m.group(1)}}}$', text)
    
    # Rule 2: Any letter immediately followed by digits → subscript the digits
    #     (e.g. v1 → v₁, H2O → H₂O, T12 → T₁₂)
    text = re.sub(r'([A-Za-z])([0-9]+)', r'\1$_{\2}$', text)
    
    return text

def compute_max_product(N, n0, idx_P):
    """
    Compute the maximum theoretical increase in species P achievable by
    any combination of reaction extents, subject to no species going
    below zero.

    The linear programme is:
        maximise   N[idx_P, :] · ξ
        subject to n0 + N · ξ >= 0   for all species
        ξ unbounded (reversible reactions: each ξ_j can be + or -)

    Parameters
    ----------
    N     : np.ndarray, shape (n_species, n_reactions)
            Stoichiometric matrix. Negative = reactant, positive = product.
    n0    : np.ndarray, shape (n_species,)
            Initial concentration vector.
    idx_P : int
            Index of the product species in N and n0.

    Returns
    -------
    max_delta_P : float
        Maximum achievable Δn_P = n_P_final - n0[idx_P].
        np.inf  if the LP is unbounded (product unconstrained).
        np.nan  if the LP failed for any other reason.
        A finite value (possibly <= 0) otherwise.
    xi_opt : np.ndarray or None
        Optimal reaction extent vector, or None if not available.
    """
    n_species, n_reactions = N.shape

    # Objective: maximise N[idx_P, :] · ξ
    # linprog minimises, so negate
    c = -N[idx_P, :]          # shape (n_reactions,)

    # Constraints: n0 + N · ξ >= 0
    # Rewrite as: -N · ξ <= n0
    A_ub = -N                  # shape (n_species, n_reactions)
    b_ub = n0                  # shape (n_species,)

    # ξ is free (unbounded in both directions) because reactions are reversible
    bounds = [(None, None)] * n_reactions

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    if res.status == 3:
        # LP is unbounded: product P can be made in unlimited quantity.
        # This should not happen for a physically meaningful network but
        # can occur if the stoichiometric matrix has a null-space direction
        # that keeps all concentrations non-negative while increasing P
        # without limit.
        return np.inf, None

    if not res.success:
        # LP failed for a numerical or structural reason
        return np.nan, None

    max_delta_P = float(-res.fun)   # un-negate the minimised objective
    return max_delta_P, res.x


def compute_structural_yield(N, n0, idx_P, final_n_P):
    """
    Compute the structural yield for one species P at one grid point.

    Yield = (observed Δn_P) / (max theoretical Δn_P)

    Returns
    -------
    float
        Yield value, typically in (-inf, 1].
        NaN if:
          - max_delta_P <= 0  (P cannot be produced from n0)
          - max_delta_P is inf or nan (LP unbounded or failed)
          - final_n_P is NaN (integration failed at this grid point)
    """
    # Integration failure propagates as NaN
    if np.isnan(final_n_P):
        return np.nan

    max_delta_P, _ = compute_max_product(N, n0, idx_P)

    # Unbounded or LP failure
    if not np.isfinite(max_delta_P):
        return np.nan

    # P cannot be produced from this initial state
    # (includes max_delta_P == 0 and max_delta_P < 0)
    if max_delta_P <= 0:
        return np.nan

    delta_P_observed = final_n_P - n0[idx_P]
    return float(delta_P_observed / max_delta_P)



# ----------------------------------------------------------------------------

# check olaf

gml_dir = r"valid_nets"
# gml_dir = r"valid_nets34"
# gml_dir = r"valid_extra"

# filename = "6__283_752_965_1076"

# k_str = "r1,0,39.34,r2,60.5816,0.256348,r3,0.495812,105.855,r4,94.3465,0.439455"
# init_conc_str = "s1,0.1"

# k_str = "r1,0.991638,4713.71,r2,0.017068,9.94083,r3,32.8463,0.13775,r4,0.0550353,0.593399"
# init_conc_str = "s1,0.9"

# k_str = "r1,132.45,0,r2,0.297852,2.5651,r3,14.7296,0.139233,r4,0,0.0238918"
# init_conc_str = "s1,0.7,s3,0.1"

# k_str = "r1,4892.74,17.545,r2,0.491844,0.183527,r3,1.18274,309.409,r4,0.0802767,148.605"
# init_conc_str = "s1,0.1,s2,0.5"

# k_str = "r1,614.771,0.180377,r2,201.251,359.399,r3,22.1498,1.21806,r4,20.7223,2.56307"
# init_conc_str = "s1,0.1,s2,0.5,s3,0.3"

# k_str = "r1,167.653,0.0625437,r2,81.5541,0.195352,r3,3739.77,0.349785,r4,92.3369,182.944"
# init_conc_str = "s2,0.1,s3,0.5,s5,0.1"

# filename = "9__1333_8536_8832_9622_9668_9682"

# k_str = "r1,0.121014,433.091,r2,8.19437,0.873813,r3,2961.34,0,r4,11.4588,10.2035,r5,0.0296844,1.69461,r6,6.82822,361.192"
# init_conc_str = "s2,0.3"

# k_str = "r1,0.121014,433.091,r2,8.19437,0.873813,r3,2961.34,0,r4,11.4588,10.2035,r5,0.0296844,1.69461,r6,6.82822,361.192"
# init_conc_str = "s2,0.1"

# k_str = "r1,0.223917,591.39,r2,0,186.666,r3,34.9298,324.353,r4,275.924,7772.61,r5,619.182,7.34497,r6,250.14,0"
# init_conc_str = "s4,0.9,s6,0.9"

# k_str = "r1,14.0044,0.0230012,r2,6.2738,15.7022,r3,0.10566,47.8277,r4,3.2472,0.0564974,r5,24.9527,0.0798791,r6,0.437553,600.971"
# init_conc_str = "s1,0.5,s7,0.9"

# k_str = "r1,0,0.0534632,r2,10.6479,0,r3,0.182988,0.229077,r4,0,0.0304953,r5,10.2145,806.862,r6,1.72894,793.901"
# init_conc_str = "s2,0.9,s6,0.9,s8,0.3"

# filename = "11__645_10796_22745_24688_26137_29930_32208_32493"

# k_str = "r1,0.0277123,4.7855,r2,3414.29,7.45087,r3,11.8097,3458.04,r4,5729.13,0.0166082,r5,781.357,0.0992935,r6,4.62208,0,r7,15.8282,70.188,r8,0.2373,0.495281"
# init_conc_str = "s2,0.5"

# k_str = "r1,5.1183,4.17965,r2,49.911,0.0200695,r3,1.20617,0.0161079,r4,1.20734,0.037717,r5,0.0159123,0.324023,r6,0.0275523,1125.68,r7,0.447831,0.135631,r8,4151.85,30.2129"
# init_conc_str = "s2,0.5,s9,0.1"

# k_str = "r1,72.7077,3.18782,r2,0.157368,6.02173,r3,234.046,0.267771,r4,5.27356,1532.71,r5,115.566,0.169308,r6,0.754791,2492.99,r7,22.2699,0.121071,r8,8.05226,0.939604"
# init_conc_str = "s3,0.5,s5,0.5,s10,0.9"

# filename = "13__1052_11860_14858_20020_23959_25370_26880_28138_71439_81259_82511"

# k_str = "r1,8351.98,0.322625,r2,52.2829,0.527638,r3,0.0265173,162.605,r4,7.47607,0.345949,r5,0.0513928,295.617,r6,54.3401,0,r7,0.0445876,7.61404,r8,0.456006,0,r9,0,217.884,r10,572.143,0.0751399,r11,0.0430558,0.493342"
# init_conc_str = "s8,0.5"

# k_str = "r1,7054.29,0.905986,r2,189.084,0.0137897,r3,12.0321,71.8999,r4,82.5272,423.597,r5,55.3441,0,r6,7.64737,0.572247,r7,923.928,0.236126,r8,36.356,0.0219311,r9,0,0.0459409,r10,0,92.067,r11,0.960771,9715.28"
# init_conc_str = "s2,0.7,s8,0.9"

# k_str = "r1,0.0192109,0.0481632,r2,0,1.52446,r3,15.7858,29.11,r4,624.554,123.727,r5,0.0488531,0.462772,r6,0.122101,0.0401131,r7,6237.92,27.791,r8,0,0.633117,r9,5.86243,191.125,r10,945.511,954.103,r11,1.06775,2.50537"
# init_conc_str = "s4,0.3,s6,0.1,s7,0.1"
# filename = "7__200_824_1651_2221"
# k_str = "r1,831.349,0.36787,r2,0.303597,95.7744,r3,1.03175,61.432,r4,1.86602,932.84"
# init_conc_str = "s3,0.9,s5,0.3"


# filename = "6__109_184"
# labels_dict = {'s2' : 'D', 's3' : 'A', 's4' : 'C', 's6' : 'B'}

# Graph Attributes:
#   network_code: 6__109_184

# === Bipartite Node Sets ===
# reactions: ['r1', 'r2']
# species: ['s2', 's3', 's4', 's6']

# === Edges ===
# (s4, r1): -1   s4 -> C
# (s6, r1): 1    s6 -> B
# (s3, r1): 2    s3 -> A
# (s3, r2): -1   s3 -> A
# (s6, r2): -2   s6 -> B
# (s2, r2): 1    s2 -> D
# {'r1': {'s3': 2, 's4': -1, 's6': 1}, 'r2': {'s2': 1, 's3': -1, 's6': -2}}


# # 5 *
# k_str = "r1,1.35326,143.506,r2,28.7248,8.17302"
# init_conc_str = "s2,0.1"
# # init_conc_str = "s2,0.5"
# products = ["s4", "s6"]
# #9
# k_str = "r1,39.0708,736.81,r2,2.34853,87.8856"
# # init_conc_str = "s2,0.1"
# init_conc_str = "s2,0.9"
# products = ["s4", "s6"]
# #31
# k_str = "r1,54.1405,0.151298,r2,1752.6,40.9937"
# # init_conc_str = "s4,0.1"
# init_conc_str = "s4,0.9"
# products = ["s2", "s3"]
# #33 **** ===================================================
# k_str = "r1,3.558,0.0262144,r2,48.1899,0.0177802"
# # init_conc_str = "s4,0.1"
# init_conc_str = "s4,0.9"
# products = ["s2", "s3"]
# #75
# k_str = "r1,32.7959,0.0255284,r2,252.233,4.25267"
# # init_conc_str = "s4,0.1"
# init_conc_str = "s4,0.9"
# products = ["s2", "s3"]
# #79 ***
# k_str = "r1,12.3381,0.0137392,r2,12.8107,0.0560334"
# init_conc_str = "s4,0.1"
# # init_conc_str = "s4,0.9"
# products = ["s2", "s3"]
# #135
# k_str = "r1,2.95207,153.772,r2,1.00268,73.2619"
# # init_conc_str = "s2,0.1"
# init_conc_str = "s2,0.9"
# products = ["s4", "s6"]
# #159 **
# k_str = "r1,0.520497,37.6817,r2,0.0173238,14.3356"
# # init_conc_str = "s2,0.1"
# init_conc_str = "s2,0.9"
# products = ["s4", "s6"]
# #191
# k_str = "r1,2.21927,0.537314,r2,37.4714,0.0173036"
# # init_conc_str = "s4,0.1"
# init_conc_str = "s4,0.9"
# products = ["s2", "s3"]
# #199
# k_str = "r1,61.8946,27.349,r2,10.9741,0.032752"
# init_conc_str = "s4,0.1"
# # init_conc_str = "s4,0.9"
# products = ["s2", "s3"]


# filename = "15__28195_58350_62509_87966_102047_117973_124910_145413_156524_175697_176792_180089_180848"
# k_str = "r1,10.2876,11.5746,r2,12.1167,10.5786,r3,11.6312,10.0578,r4,10.9134,11.0044,r5,1.75692,10.42,r6,11.685,7.27888,r7,11.2474,12.1109,r8,13.4741,0.0,r9,10.9364,10.7515,r10,5.69922,12.3836,r11,10.7397,0.0,r12,10.6987,0.0,r13,11.5245,0.0"
# init_conc_str = "s1,0.1,s4,0.1,s13,0.1"
# # init_conc_str = "s8,0.9,s9,0.9,s12,0.5"
# products = ["s3", "s15"]


# filename = "15__1124_18163_19759_23035_26048_69853_86354_86766_125349_125497_129539_139906_142931"
# # 16
# k_str = "r1,556.362,157.013,r2,177.664,2.54631,r3,15.2723,2.92716,r4,6.64627,1772.43,r5,1.26583,0.0827576,r6,819.024,0.0151872,r7,29.6162,0.113054,r8,0.392748,0.0457055,r9,0.431787,2133.72,r10,2158.36,1305.7,r11,1144.46,391.135,r12,0.373744,5645.08,r13,0.0310063,3995.25"
# # init_conc_str = "s1,0.1,s11,0.3"
# init_conc_str = "s1,0.5,s11,0.9"
# products = ["s3", "s4"]
# # 68
# k_str = "r1,0.173812,3.45076,r2,1101.94,462.776,r3,0.926562,114.328,r4,9366.19,0.0186407,r5,91.0602,0.540214,r6,1390.88,4412.6,r7,216.356,7.09948,r8,212.514,0.565952,r9,1332.21,5.16797,r10,31.4026,4.91503,r11,1101.02,0.031804,r12,4194.52,0.0642335,r13,838.884,129.712"
# init_conc_str = "s3,0.9,s4,0.1"
# products = ["s1", "s2"]
# # 181 *
# k_str = "r1,0.0483429,0.0249912,r2,0.0404922,2.0906,r3,77.6657,2.18098,r4,85.8377,3031.28,r5,7828.59,0.136092,r6,25.0996,12.4734,r7,254.743,4.37308,r8,75.8416,142.438,r9,14.5597,411.303,r10,49.036,293.075,r11,3612.73,0.0182376,r12,61.5076,0.379661,r13,2626,0.40596"
# init_conc_str = "s3,0.7,s4,0.5"
# products = ["s1", "s11"]


### largest example
# filename = "15__8993_10100_17979_20693_46855_47543_56626_72242_119612_138438_139772_143070_155588"
# ## 8207
# k_str = "r1,0.046267,4.61977,r2,2.02429,0.148126,r3,161.663,0.529727,r4,0.182717,8.91007,r5,1.34851,218.82,r6,3.70783,20.3123,r7,0.282313,3024.25,r8,864.235,0.0142526,r9,562.209,23.116,r10,268.719,830.046,r11,5.28115,26.9835,r12,226.918,0.853814,r13,2494.2,1.7288"
# # init_conc_str = "s3,0.1,s4,0.1,s5,0.9"
# init_conc_str = "s3,0.7,s4,0.9,s5,0.3"
# products = ['s1', 's2', 's6', 's7', 's8', 's9', 's10', 's11', 's12', 's13', 's14', 's15']


### smallest example
gml_dir = r"valid_extra"

# filename = "6__small_eg"
# k_str = "r1,5.0,0.0,r2,5.0,0.0"
# # init_conc_str = "A,0.1,B,0.9"
# init_conc_str = "A,0.9,B,0.1"
# products = ['C', 'D']

# filename = "6__small_eg2"
# k_str = "r1,5.0,0.0,r2,5.0,0.0,r3,0.0,0.0"
# init_conc_str = "A,0.1,B,0.9"
# # init_conc_str = "A,0.9,B,0.1"
# # init_conc_str = "A,0.9,B,0.9"
# products = ['C', 'D', 'X']

filename = "6__small_eg3"
k_str = "r1,5.0,0.0,r2,5.0,0.0"
# init_conc_str = "A,0.1,B,0.9"
init_conc_str = "A,0.9,B,0.1"
products = ['C', 'D']

# ----------------------------------------------------------------------------

first_step=1e-6
max_step=0.1
rtol=1e-3
atol=1e-6

# ----------------------------------------------------------------------------

G = nx.read_gml(os.path.join(gml_dir, filename+'.gml'))
print_graph(G)
species   = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'species']
reactions = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'reactions']
n_species = len(species)
n_reactions = len(reactions)

stoich_dict = stoichiometries(G)
print(stoich_dict)

# Build stoichiometric matrix N, shape (n_species, n_reactions)
species_index   = {s: i for i, s in enumerate(species)}
print('species_index', species_index)
reaction_index  = {r: j for j, r in enumerate(reactions)}
print('reaction_index', reaction_index)

N = np.zeros((n_species, n_reactions), dtype=np.float64)
for r, stoich in stoich_dict.items():
    j = reaction_index[r]
    for sp, coeff in stoich.items():
        i = species_index[sp]
        N[i, j] = coeff


order_dict = {r: {s: abs(stoich_coeff) for s, stoich_coeff in stoich_dict[r].items()} for r, rs in stoich_dict.items()}

k_dict = k_str2dict(k_str)
init_conc = conc_str2dict(init_conc_str)
print('init_conc',init_conc)

ode_func, ode_species = graph2ode(G, k_dict, order_dict)
sol = solve_ode_system(ode_func, ode_species, init_conc, first_step, max_step, rtol, atol, t_span=(0, 1), use_steady_state_event=False)
print(f"Integration completed: success={sol.success}, final t={sol.t[-1]}, status={sol.status}, message={sol.message}")

ode_species_index = [species_index[s] for s in ode_species]
N_ode = N[ode_species_index, :]
print('ode_species', ode_species)
print('ode_species_index', ode_species_index)
print('sol.y',sol.y.shape, len(sol.y))
n0 = [max(init_conc.get(sp, 0.0), 0.0) for sp in ode_species]
print('n0', n0)

substrate_indices =  [ode_species.index(s) for s in init_conc.keys()]
print('Substrate indices', substrate_indices)
ode_products = [s for s in ode_species if s in products]
print("ode_products", ode_products)
ode_product_index = [ode_species.index(s) for s in ode_products]
print('ode_product_index', ode_product_index)
y_prod = sol.y[ode_product_index]
print(y_prod.shape)

ylds = np.array([
    [compute_structural_yield(N_ode, n0, idx, val) for val in row]
    for idx, row in zip(ode_product_index, y_prod)
])

print()
print('yields')
for i, s in enumerate(ylds[:,-1]):
	print(f"{ode_products[i]}: {s:.6f}")
print('--------\n')
y_lim = ylds.max()+0.05

# plt.figure()
# for i, sp in enumerate(ode_species):
#     plt.plot(sol.t, sol.y[i], label=sp)
#     print(f"{sp} {sol.y[i,-1]:.6f}")
# plt.show()

# plt.figure()
fig, ax = plt.subplots()
for i, sp in enumerate(ode_products):
    plt.plot(sol.t, ylds[i], label=sp, linewidth=2.0)
    # plt.plot(sol.t, ylds[i], label=subscript_text(sp), linewidth=2.0)
    # ax.plot(sol.t, ylds[i], label=subscript_text(sp), linewidth=2.0)
    # ax.plot(sol.t, ylds[i], label=labels_dict[sp])

# handles, labels = ax.get_legend_handles_labels()
# combined = list(zip(handles, labels))
# sorted_combined = sorted(combined, key=lambda x: int(re.search(r'\d+', x[1]).group()))
# sorted_handles, sorted_labels = zip(*sorted_combined)

plt.xlim(0,1)
# plt.ylim(0,1)
plt.ylim(0.0,1.0)
plt.xlabel("Time")
plt.ylabel("Yield")

plt.legend()
# plt.legend(ncol=3)
# leg = ax.legend(sorted_handles, sorted_labels, ncol=2, loc='center right', handlelength=1.5, labelspacing = 0.2, columnspacing=1.0)
# leg.set_bbox_to_anchor((1.0, 0.6))
# leg = ax.legend(sorted_handles, sorted_labels, ncol=2, loc='upper left', handlelength=1.5, labelspacing = 0.2, columnspacing=1.0)


# handles, labels = ax.get_legend_handles_labels()
# new_order = [1, 0] 
# reordered_handles = [handles[i] for i in new_order]
# reordered_labels = [labels[i] for i in new_order]
# plt.legend(reordered_handles, reordered_labels)

# plt.grid()
# plt.tight_layout()
# plt.savefig('sw_20260401_6__109_184_crn33_c0.1.png', dpi=300, bbox_inches='tight')
# plt.savefig('sw_20260401_6__109_184_crn33_c0.9.png', dpi=300, bbox_inches='tight')

# plt.savefig('sw_15__8993_10100_17979_20693_46855_47543_56626_72242_119612_138438_139772_143070_155588_crn8207_s3,0.1,s4,0.1,s5,0.9.png', dpi=300, bbox_inches='tight')
# plt.savefig('sw_15__8993_10100_17979_20693_46855_47543_56626_72242_119612_138438_139772_143070_155588_crn8207_s3,0.7,s4,0.9,s5,0.3.png', dpi=300, bbox_inches='tight')

# plt.savefig('sw_6__small_eg_A,0.1,B,0.9.png', dpi=300, bbox_inches='tight')
# plt.savefig('sw_6__small_eg_A,0.9,B,0.1.png', dpi=300, bbox_inches='tight')

# # plt.savefig('sw_6__small_eg3_A,0.1,B,0.9.png', dpi=300, bbox_inches='tight')
# plt.savefig('sw_6__small_eg3_A,0.9,B,0.1.png', dpi=300, bbox_inches='tight')
plt.show()