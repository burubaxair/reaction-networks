from integrator import elementary_reaction, create_ode_system, solve_ode_system
from visualizer import plot_conc_time
import numpy as np

# Reaction 1: 2A + B <=> C + D
rxn1 = {
	'reactants' : {'A': 2, 'B': 1},   
    'products'  : {'C': 1, 'D': 1}, 
    'k_forward' : 0.1, 
    'k_reverse' : 0.05
}

# Reaction 2: C -> E
rxn2 = {
    'reactants' : {'C': 1},
    'products'  : {'E': 1},
    'k_forward' : 0.2,
    'k_reverse' : 0.0         # irreversible
}

reactions = [rxn1, rxn2]
initial_conc = {'A': 1.0, 'B': 1.0, 'C': 0.0, 'D': 0.0, 'E': 0.0}

# first_step = 0.001 
# max_step = 1000
# atol = 1e-6
# rtol = 1e-3

first_step=None
max_step=np.inf
rtol=1e-3
atol=1e-6

ode_func, species = create_ode_system(reactions)
sol = solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span=(0, 20))
plot_conc_time(sol, species)

