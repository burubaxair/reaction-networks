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

    Raises:
    - ValueError: if reaction dictionary is missing required keys or if reactants or products dictionaries are empty
    - ValueError: if sum of stoichiometric coefficients in either reactants or products is not positive
    """

    required_keys = {'reactants', 'products', 'k_forward', 'k_reverse'}
    missing_keys = required_keys - reaction.keys()
    if missing_keys:
        raise ValueError(f"Reaction dictionary missing required keys: {missing_keys}")

    if not reaction['reactants']:
        raise ValueError("Reactants dictionary cannot be empty")
    if not reaction['products']:
        raise ValueError("Products dictionary cannot be empty")

    if sum(reaction['reactants'].values()) <= 0 or sum(reaction['products'].values()) <= 0:
        raise ValueError("Sum of stoichiometric coefficients must be greater than 0 for both reactants and products")
    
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

    Raises:
    - ValueError: if the reactions list is empty
    """

    if not reactions:
        raise ValueError("Reactions list cannot be empty")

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
    - first_step: initial step size for solver
    - max_step: maximum step size for solver
    - rtol: relative tolerance for solver
    - atol: absolute tolerance for solver
    - t_span: tuple (t_start, t_end)
    - t_eval: array of time points for output (optional)
    - method: solver method (default 'LSODA')
    
    Returns:
    - sol: solution object from solve_ivp
    
    Raises:
    - ValueError: if t_span[0] >= t_span[1] or if rtol or atol or first_step or max_step are not positive
    - ValueError: if an unsupported solver method
    """

    if t_span[0] >= t_span[1]:
        raise ValueError("t_span must have t_start < t_end")
    if rtol <= 0 or atol <= 0:
        raise ValueError("rtol and atol must be positive")
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 200)
    if first_step <= 0 or max_step <= 0:
        raise ValueError("first_step and max_step must be positive")
    valid_methods = {'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'}
    if method not in valid_methods:
        raise ValueError(f"Invalid solver method: {method}. Must be one of {sorted(valid_methods)}")

    conc0 = [max(initial_conc.get(sp, 0.0), 0.0) for sp in species]
    sol = solve_ivp(ode_func, t_span, conc0, method=method, t_eval=t_eval, first_step=first_step, max_step=max_step, rtol=rtol, atol=atol)
    return sol
