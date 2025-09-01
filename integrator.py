import numpy as np
from scipy.integrate import solve_ivp


def elementary_reaction(conc, reaction):
    """
    Compute net rate for an elementary reaction
    
    Parameters:
    - conc: dict {species: concentration}
    - reaction: dict with keys
        - reactants: dict {species: stoich_coeff}
        - products: dict {species: stoich_coeff}
        - k_forward: forward rate constant
        - k_reverse: reverse rate constant
    
    Returns:
    - net_rate: float, net reaction rate (forward - reverse)
    """
    r_forward = reaction['k_forward']
    for sp, stoich_coeff in reaction['reactants'].items():
        c = max(conc.get(sp, 0.0), 0.0)  # Non-negative for stability
        r_forward *= c ** stoich_coeff
    
    r_reverse = reaction['k_reverse']
    for sp, stoich_coeff in reaction['products'].items():
        c = max(conc.get(sp, 0.0), 0.0)
        r_reverse *= c ** stoich_coeff
    
    net_rate = r_forward - r_reverse
    return net_rate


def create_ode_system(reactions):
    """
    Create ODE function and initial conditions for the reaction network
    to be solved using scipy.integrate.solve_ivp

    Parameters:
    - reactions: list of dictionaries, each with keys 'reactants', 'products', 'k_forward', 'k_reverse'
    
    Returns:
    - ode_func: function(t, y) -> dy/dt : a 'fun' parameter in the scipy.integrate.solve_ivp
    - species: list of species names (in order)
    """

    # Extract all unique species from reactions, and sort them for consistent order
    species = set()
    for rxn in reactions:
        species.update(rxn['reactants'].keys())
        species.update(rxn['products'].keys())
    species = sorted(species)  
    species_idx = {sp: i for i, sp in enumerate(species)}
    
    def ode_func(t, y):
        # Convert y array to concentration dict
        conc = {sp: max(y[i], 0.0) for sp, i in species_idx.items()}
        dcdt = {sp: 0.0 for sp in species}
        
        # Sum contributions from each reaction
        for rxn in reactions:
            net_rate = elementary_reaction(conc, rxn)
            # dcdt for reactants (consumed)
            for sp, stoich_coeff in rxn['reactants'].items():
                if sp in dcdt:
                    dcdt[sp] -= stoich_coeff * net_rate
            # dcdt for products (formed)
            for sp, stoich_coeff in rxn['products'].items():
                if sp in dcdt:
                    dcdt[sp] += stoich_coeff * net_rate
        
        return [dcdt[sp] for sp in species]
    
    return ode_func, species


def solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span, t_eval=None, method='LSODA'):
    """
    Solve the ODE system
    
    Parameters:
    - ode_func: ODE function
    - species: list of species names (in order, obtained from create_ode_system)
    - initial_conc: dict {species: initial_concentration}
    - t_span: tuple (t_start, t_end)
    - t_eval: array of time points for output (optional)
    - method: solver method (default 'LSODA')
    
    Returns:
    - sol: solution object from solve_ivp
    """
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 200)

    conc0 = [initial_conc.get(sp, 0.0) for sp in species]
    sol = solve_ivp(ode_func, t_span, conc0, method=method, t_eval=t_eval, first_step=first_step, max_step=max_step, rtol=rtol, atol=atol)
    return sol
