import numpy as np
from scipy.integrate import solve_ivp
import math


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


def solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span, t_eval=None, method='LSODA', use_steady_state_event=True, max_conc=1e3):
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
    - use_steady_state_event: bool, whether to stop at steady state (default True)
    - max_conc: float, maximum allowable concentration (default 1e3)
    
    Returns:
    - sol: solution object from solve_ivp
    
    Raises:
    - ValueError: if t_span[0] >= t_span[1] or if rtol, atol, first_step, max_step, max_conc are not positive
    - ValueError: if an unsupported solver method or ode_func is None
    """

    if ode_func is None:
        raise ValueError("ODE function cannot be None")
    if t_span[0] >= t_span[1]:
        raise ValueError("time span start must be less than end")
    if rtol <= 0 or atol <= 0:
        raise ValueError("rtol and atol must be positive")
    if first_step <= 0 or max_step <= 0:
        raise ValueError("first step and max step must be positive")
    if max_conc <= 0:
        raise ValueError("max concentration must be positive")
    valid_methods = {'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'}
    if method not in valid_methods:
        raise ValueError(f"Invalid solver method. Valid methods are RK45, RK23, DOP853, Radau, BDF, LSODA")

    conc0 = [max(initial_conc.get(sp, 0.0), 0.0) for sp in species]
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 50)

    # Define events
    events = []
    # Event 1: Stop when any concentration exceeds max_conc
    def max_conc_event(t, y):
        return max_conc - np.max(y)  # Zero when max(y) = max_conc
    max_conc_event.terminal = True
    max_conc_event.direction = -1  # Trigger when max(y) crosses max_conc from below
    events.append(max_conc_event)

    # Event 2: Stop at steady state (if enabled)
    if use_steady_state_event:
        def steady_state_event(t, y):
            dydt = ode_func(t, y)
            return np.max(np.abs(dydt)) - 1e-6  # Stop when max |dcdt| < 1e-6
        steady_state_event.terminal = True
        events.append(steady_state_event)

    sol = solve_ivp(
        ode_func,
        t_span,
        conc0,
        method=method,
        t_eval=t_eval,
        first_step=first_step,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        events=events if events else None
    )

    return sol

def graph2ode(graph, reaction_constants_dict, reaction_orders_dict):
    """
    Create ODE function and initial conditions for the bipartite reaction network graph
    to be solved using scipy.integrate.solve_ivp

    Parameters:
    - graph: nx.Graph, the bipartite graph with nodes having 'bipartite' attribute 'reactions' or 'species'
    - reaction_constants_dict: a dictionary, reaction label -> (k_forward, k_backward)
    - reaction_orders_dict: a dictionary of dictionaries, reaction label -> {species label -> reaction order}
    
    Returns:
    - ode_func: function(t, y) -> dy/dt : a 'fun' parameter in the scipy.integrate.solve_ivp
    - species: list of species labels (in order)
    """

    if not graph.nodes:
        raise ValueError("No nodes found in the graph")
    
    if not isinstance(reaction_constants_dict, dict):
        raise ValueError("Dictionary of reaction constants is not found")
    for k_tuple in reaction_constants_dict.values():
        if not isinstance(k_tuple, tuple) or len(k_tuple) != 2:
            raise ValueError("One of reaction constants is not a tuple or not a tuple of two elements")
        for k in k_tuple:
            if not isinstance(k, float):
                raise ValueError("One of reaction constants is not a float")
   
    if not isinstance(reaction_orders_dict, dict):
        raise ValueError("Dictionary of reaction orders is not found")
    for r_dict in reaction_orders_dict.values():
        if not isinstance(r_dict, dict):
            raise ValueError("Dictionary of reaction orders must be a dictionary of dictionaries")
        for reaction_order in r_dict.values():
            if not isinstance(reaction_order, (int, float)):
                raise ValueError("One of reaction orders is not a float")           

    species = sorted([n for n, d in graph.nodes(data=True) if d.get("bipartite") == 'species'])
    if not species:
        raise ValueError("There should be species in the network")
    species_idx = {s: i for i, s in enumerate(species)}

    reactions_dict = {r : {s : int(graph[r][s].get('stoich_coeff', 0)) 
                               for s in graph.neighbors(r) if graph.nodes[s].get('bipartite') == 'species'}
                          for r, data in graph.nodes(data=True) if data.get('bipartite') == 'reactions'}

    if not reactions_dict:
            raise ValueError("There should be reactions in the network")

    # Validate that reaction_constants_dict and reaction_orders_dict keys match reaction nodes
    reaction_nodes = set(reactions_dict.keys())
    reaction_constants_keys = set(reaction_constants_dict.keys())
    reaction_orders_keys = set(reaction_orders_dict.keys())
    if reaction_nodes != reaction_constants_keys:
        raise ValueError("Mismatch in reaction constants")
    if reaction_nodes != reaction_orders_keys:
        raise ValueError("Mismatch in reaction orders")

    # Validate reaction orders for each reaction
    for r, r_dict in reaction_orders_dict.items():
        reaction_species = set(s for s in graph.neighbors(r) if graph.nodes[s].get('bipartite') == 'species')
        if not (set(r_dict.keys()) == reaction_species):
            raise ValueError("There should be a reaction order for every reaction and every species participating in that reaction")


    def ode_func(t, y):
        MIN_CONC = 1e-20  # Small positive value
        # Convert y array to concentration dict
        conc = {s: max(y[i], MIN_CONC) for s, i in species_idx.items()}
        dcdt = {s: 0.0 for s in species}

        # Set a threshold for concentration power to prevent overflow
        CONCENTRATION_THRESHOLD = 1e100
        
        # Sum contributions from each reaction
        for r, r_dict in reactions_dict.items():
            k_f, k_b = reaction_constants_dict[r]
            forward_rate = k_f
            backward_rate = k_b
            for s, stoich_coeff in r_dict.items():
                conc_value = conc[s]
                order = reaction_orders_dict[r][s]
                conc_value_order = conc_value ** order
                if conc_value_order > CONCENTRATION_THRESHOLD:
                    raise ValueError("Concentration is too large")
                if stoich_coeff < 0:
                    forward_rate *= conc_value_order
                if stoich_coeff > 0:
                    backward_rate *= conc_value_order
            rate = forward_rate - backward_rate

            
            for s, stoich_coeff in r_dict.items():
                if s in dcdt:
                    dcdt[s] += stoich_coeff * rate
        
        return [dcdt[s] for s in species]
    
    return ode_func, species

