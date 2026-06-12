import numpy as np 
import pandas as pd 
from integrator import graph2ode, solve_ode_system, create_ode_system
import networkx as nx
from analysis import stoichiometries
import os
import pickle
# ----------------------------------------------------------------------------

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', 1000)

np.set_printoptions(legacy='1.25')

# ----------------------------------------------------------------------------
def conc_str2dict(conc_str):
	conc_parts = conc_str.split(',')
	return dict(zip(conc_parts[0::2], map(float, conc_parts[1::2])))

def k_str2dict(k_str):
	data = k_str.split(',')
	return {data[i]: (float(data[i+1]), float(data[i+2])) for i in range(0, len(data), 3)}

def compute_kinetics(csv_files, outdir):
	df = pd.concat(pd.read_csv(f, sep=r"\s+") for f in csv_files)
	os.makedirs(outdir, exist_ok=True)

	for n in range(df.shape[0]):
		# file products rate_constants selratio cons1 ymax1 p_conc1 cons2 ymax2 p_conc2
		df_line = df.iloc[n,:]
		filename = df_line['file']
		k_dict = k_str2dict(df_line['rate_constants'])


		G = nx.read_gml(os.path.join(gml_dir, filename+'.gml'))
		stoich_dict = stoichiometries(G)
		order_dict = {r: {s: abs(stoich_coeff) for s, stoich_coeff in stoich_dict[r].items()} for r, rs in stoich_dict.items()}

		init_conc1 = conc_str2dict(df_line['cons1'])
		ode_func, ode_species1 = graph2ode(G, k_dict, order_dict)
		sol1 = solve_ode_system(ode_func, ode_species1, init_conc1, first_step, max_step, rtol, atol, t_span=(0, 1), use_steady_state_event=False)
		# print(f"Integration completed: success={sol1.success}, final t={sol1.t[-1]}, status={sol1.status}, message={sol1.message}")
		threshold = 1e-8
		sol1.y[np.abs(sol1.y) < threshold] = 0.0
		# print(sol1.y[:, -1])

		init_conc2 = conc_str2dict(df_line['cons2'])
		ode_func, ode_species2 = graph2ode(G, k_dict, order_dict)
		sol2 = solve_ode_system(ode_func, ode_species2, init_conc2, first_step, max_step, rtol, atol, t_span=(0, 1), use_steady_state_event=False)
		# print(f"Integration completed: success={sol2.success}, final t={sol2.t[-1]}, status={sol2.status}, message={sol2.message}")
		threshold = 1e-8
		sol2.y[np.abs(sol2.y) < threshold] = 0.0
		# print(sol2.y[:, -1])

		out_name = "n"+str(n)+"__"+df_line['file']
		data = {'p_str' : df_line['products'], 'selratio'  :  df_line['selratio'], 
		        'ymax1' : df_line['ymax1'], 'p_conc1' : df_line['p_conc1'], 'conc1_str' : df_line['cons1'], 'ode_species1' : ode_species1, 'sol1' : sol1,
		        'ymax2' : df_line['ymax2'], 'p_conc2' : df_line['p_conc2'], 'conc2_str' : df_line['cons2'], 'ode_species2' : ode_species2, 'sol2' : sol2}
		with open(f'{outdir}/{out_name}.pkl', 'wb') as f:
			pickle.dump(data,f)
# ----------------------------------------------------------------------------

gml_dir = '../valid_nets'

csv_files_1 = [
    '1reactant/chooseforkinetics_1reactant_20260310.csv',
    '1reactant/chooseforkinetics_1reactant_4_20260310.csv',
    '1reactant/chooseforkinetics_1reactant_3_20260310.csv'
]

csv_files_2 = [
    '2reactants/chooseforkinetics_2reactants_20260310.csv',
    '2reactants/chooseforkinetics_2reactants_4_20260310.csv',
]

csv_files_3 = [
    'chooseforkinetics20260310.csv',
]

outdir1d = "1reactant/kinetics_1reactant20260311"
outdir2d = "2reactants/kinetics_2reactants20260311"
outdir3d = "kinetics20260311"


# ----------------------------------------------------------------------------

first_step=1e-3
max_step=1.0
rtol=1e-3
atol=1e-6

# ----------------------------------------------------------------------------
print("Calculating kinetics for 1 reactant...")
compute_kinetics(csv_files_1, outdir1d)
print("Done")
print("Calculating kinetics for 2 reactants...")
compute_kinetics(csv_files_2, outdir2d)
print("Done")
print("Calculating kinetics for 3 reactants...")
compute_kinetics(csv_files_3, outdir3d)
print("Done")
# ----------------------------------------------------------------------------