import pytest
import numpy as np
import networkx as nx
import math
from scipy.integrate import solve_ivp
from integrator import elementary_reaction, create_ode_system, solve_ode_system, graph2ode

# ================================= Test elementary_reaction =================================

@pytest.mark.parametrize("reaction, conc, expected", [
    # Reaction 1: 2A + B <=> C + D
    (
        {
            'reactants': {'A': 2, 'B': 1}, 
            'products': {'C': 1, 'D': 1},
            'k_forward': 0.1,
            'k_reverse': 0.05
        },
        {'A': 1.0, 'B': 1.0, 'C': 0.0, 'D': 0.0},
        0.1 * 1.0**2 * 1.0 - 0.05 * 0.0 * 0.0  # k_f * [A]^2 * [B] - k_r * [C] * [D]
    ),
    # Reaction 2: C -> E
    (
        {
            'reactants': {'C': 1},
            'products': {'E': 1},
            'k_forward': 0.2,
            'k_reverse': 0.0
        },
        {'C': 0.3, 'E': 0.0},
        0.2 * 0.3 - 0.0 * 0.0  # k_f * [C] - k_r * [E]
    ),
       # Reaction 3: C <- E
    (
        {
            'reactants': {'C': 1},
            'products': {'E': 1},
            'k_forward': 0.0,
            'k_reverse': 0.2
        },
        {'C': 0.0, 'E': 0.3},
        0.0 * 0.0 - 0.2 * 0.3  # k_f * [C] - k_r * [E]
    ),
    # Reaction 4: zero concentration
    (
        {
            'reactants': {'A': 1},
            'products': {'B': 1},
            'k_forward': 1.0,
            'k_reverse': 0.5
        },
        {'A': 0.0, 'B': 1.0},
        0.0 * 0.0 - 0.5 * 1.0  # k_f * 0 - k_r * [B]
    ),
    # Reaction 5: missing concentrations
    (
        {
            'reactants': {'A': 1},
            'products': {'B': 1},
            'k_forward': 1.0,
            'k_reverse': 1.0
        },
        {'B': 1.0},  # Missing 'A'
        1.0 * 0.0 - 1.0 * 1.0  # k_f * 0 - k_r * [B] : If 'A' is missing, we assumed [A] = 0.0
    ),
    # Reaction 6: negative concentrations
    (
        {
            'reactants': {'A': 1},
            'products': {'B': 1},
            'k_forward': 1.0,
            'k_reverse': 1.0
        },
        {'A': -1.0, 'B': 1.0},
        1.0 * 0.0 - 1.0 * 1.0  # Replace negative cons with 0.0
    )
],
ids=["2A+B<=>C+D", 
     "C->E", 
     "C<-E", 
     "A<=>B, [A]=0",
     "Missing conc",
     "Negative conc"
    ]
)

def test_elementary_reaction(reaction, conc, expected):
    rate = elementary_reaction(conc, reaction)
    assert abs(rate - expected) < 1e-10, f"Expected rate {expected}, got {rate}"

@pytest.mark.parametrize(
    "reaction, missing_keys",
    [
        # Missing 'reactants'
        (
            {
                'products': {'C': 1},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "{'reactants'}"
        ),
        # Missing 'products'
        (
            {
                'reactants': {'A': 1, 'B': 1},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "{'products'}"
        ),
        # Missing 'k_forward'
        (
            {
                'reactants': {'A': 1, 'B': 1},
                'products': {'C': 1},
                'k_reverse': 1.0
            },
            "{'k_forward'}"
        ),
        # Missing 'k_reverse'
        (
            {
                'reactants': {'A': 1, 'B': 1},
                'products': {'C': 1},
                'k_forward': 2.0
            },
            "{'k_reverse'}"
        ),
        # Missing multiple keys
        (
            {
                'reactants': {'A': 1, 'B': 1}
            },
            "{'products', 'k_forward', 'k_reverse'}"
        ),
    ],
    ids=[
        "missing_reactants",
        "missing_products",
        "missing_k_forward",
        "missing_k_reverse",
        "missing_multiple_keys"
    ]
)
def test_elementary_reaction_missing_fields(reaction, missing_keys):
    with pytest.raises(ValueError, match=f"Reaction dictionary missing required keys: {sorted(missing_keys)}"):
        elementary_reaction({'A': 1.0, 'B': 1.0, 'C': 0.0}, reaction)

@pytest.mark.parametrize(
    "reaction, error_msg",
    [
        # Empty reactants
        (
            {
                'reactants': {},
                'products': {'C': 1},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "Reactants dictionary cannot be empty"
        ),
        # Empty products
        (
            {
                'reactants': {'A': 1, 'B': 1},
                'products': {},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "Products dictionary cannot be empty"
        ),
        # Both empty
        (
            {
                'reactants': {},
                'products': {},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "Reactants dictionary cannot be empty"  # First error encountered
        ),
    ],
    ids=[
        "empty_reactants",
        "empty_products",
        "both_empty"
    ]
)
def test_elementary_reaction_empty_reactants_products(reaction, error_msg):
    with pytest.raises(ValueError, match=error_msg):
        elementary_reaction({'A': 1.0, 'B': 1.0, 'C': 0.5}, reaction)


@pytest.mark.parametrize(
    "reaction, error_msg",
    [
        (
            {
                'reactants': {'A': 0},
                'products': {'B': 1},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "Sum of stoichiometric coefficients must be greater than 0 for both reactants and products"
        ),
        (
            {
                'reactants': {'A': 1},
                'products': {'B': 0},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "Sum of stoichiometric coefficients must be greater than 0 for both reactants and products"
        ),
        (
            {
                'reactants': {'A': 0},
                'products': {'B': 0},
                'k_forward': 2.0,
                'k_reverse': 1.0
            },
            "Sum of stoichiometric coefficients must be greater than 0 for both reactants and products"
        ),
    ],
    ids=[
        "zero_reactants_coeff",
        "zero_products_coeff",
        "zero_reactants_and_products_coeff",
    ]
)
def test_elementary_reaction_invalid_stoich_coeff(reaction, error_msg):
    with pytest.raises(ValueError, match=error_msg):
        elementary_reaction({'A': 1.0, 'B': 0.0}, reaction)

# ================================= Test create_ode_system =================================

def test_create_ode_system_single_reaction():
    reactions = [
        {
            'reactants': {'A': 1, 'B': 1},
            'products': {'C': 1},
            'k_forward': 2.0,
            'k_reverse': 1.0
        }
    ]
    ode_func, species = create_ode_system(reactions)
    assert species == ['A', 'B', 'C'], f"Expected species ['A', 'B', 'C'], got {species}"
    
    # Test ODE function
    t = 0.0
    y = [1.0, 2.0, 0.5]  # [A], [B], [C]
    dydt = ode_func(t, y)
    rate = 2.0 * 1.0 * 2.0 - 1.0 * 0.5  # k_f * [A] * [B] - k_r * [C]
    expected = [-rate, -rate, rate]  # d[A]/dt = -rate, d[B]/dt = -rate, d[C]/dt = rate
    assert all(abs(d - e) < 1e-10 for d, e in zip(dydt, expected)), f"Expected dydt {expected}, got {dydt}"

def test_create_ode_system_empty_reactions():
    with pytest.raises(ValueError, match="Reactions list cannot be empty"):
        create_ode_system([])

def test_create_ode_system_missing_keys():
    reactions = [{'reactants': {'A': 1}, 'k_forward': 1.0}]  # Missing 'products', 'k_reverse'
    with pytest.raises(KeyError):
        create_ode_system(reactions)


@pytest.mark.parametrize(
    "reactions, y, expected_dydt, test_id",
    [
        (
            [{'reactants': {'A': 1}, 'products': {'B': 1}, 'k_forward': 1.0, 'k_reverse': 0.0}],
            [1.0, 0.0],    # [A] = 1.0, [B] = 0.0
            [-1.0, 1.0],   # d[A]/dt = -k_f*[A], d[B]/dt = k_f*[A]
            "A -> B"
        ),
        (
            [{'reactants': {'A': 2}, 'products': {'B': 1}, 'k_forward': 1.0, 'k_reverse': 0.0}],
            [2.0, 0.0],    # [A] = 2.0, [B] = 0.0
            [-2 * 1.0 * 2.0**2, 1.0 * 2.0**2],  # d[A]/dt = -2 * k_f * [A]^2 , d[B]/dt = k_f * [A]^2
            "2A -> B"
        ),
        (
            [{'reactants': {'A': 1}, 'products': {'B': 1}, 'k_forward': 1.0, 'k_reverse': 0.0},  # A -> B
            {'reactants': {'B': 1}, 'products': {'C': 1}, 'k_forward': 0.5, 'k_reverse': 0.0}   # B -> C
            ],
            [1.0, 0.5, 0.0],  # [A] = 1.0, [B] = 0.5, [C] = 0.0
            [-1.0 * 1.0, 1.0 * 1.0 - 0.5 * 0.5, 0.5 * 0.5],  # d[A]/dt = -k_f1*[A], d[B]/dt = k_f1*[A] - k_f2*[B], d[C]/dt = k_f2*[B]
            "A -> B, B -> C"
        ),
        (
            [{'reactants': {'A': 1}, 'products': {'B': 1}, 'k_forward': 2.0, 'k_reverse': 1.0}],
            [1.0, 0.5],  # [A] = 1.0, [B] = 0.5
            [-(2.0 * 1.0 - 1.0 * 0.5), 2.0 * 1.0 - 1.0 * 0.5],  # d[A]/dt = -(k_f * [A] - k_r * [B]), d[B]/dt = k_f * [A] - k_r * [B]
            "A <=> B"
        ),
        (
            [{'reactants': {'A': 1, 'B': 1}, 'products': {'C': 1}, 'k_forward': 1.0, 'k_reverse': 0.5}],
            [0.0, 1.0, 0.5],  # [A] = 0.0, [B] = 1.0, [C] = 0.5
            [-(1.0 * 0.0 * 1.0 - 0.5 * 0.5), # d[A]/dt = -(k_f * [A] * [B] - k_r * [C]),
             -(1.0 * 0.0 * 1.0 - 0.5 * 0.5), # d[B]/dt = -(k_f * [A] * [B] - k_r * [C]),
             (1.0 * 0.0 * 1.0 - 0.5 * 0.5)],  # d[C]/dt =   k_f * [A] * [B] - k_r * [C]
             "A + B <=> C, [A] = 0"
        ),
        (
            [{'reactants': {'A': 1}, 'products': {'B': 1}, 'k_forward': 1.0, 'k_reverse': 0.0}],
            [-1.0, 0.0],  # [A] = -1.0 (-> 0), [B] = 0.0
            [-(1.0 * 0.0), 1.0 * 0.0],  # d[A]/dt = k_f * max([A], 0), d[B]/dt = k_f * max([A], 0)
            "A + B -> C, [A] = -1.0 (-> 0), [B] = 0"
        ),
        
        (
            [{'reactants': {'A': 1}, 'products': {'B': 1}, 'k_forward': 0.0, 'k_reverse': 0.0}],
            [1.0, 0.5],  # [A] = 1.0, [B] = 0.5
            [0.0, 0.0],  # No reaction progress
            "k_forward=0, k_reverse=0"
        ),
    #     (),
    #     (),

    ],
    ids=["A -> B", 
         "2A -> B", 
         "A -> B, B -> C", 
         "A <=> B", 
         "A + B <=> C, [A] = 0", 
         "A + B -> C, [A] = -1.0 (-> 0), [B] = 0",
         "k_forward=0, k_reverse=0"]
)
def test_create_ode_system_dcdt(reactions, y, expected_dydt, test_id):
    ode_func, species = create_ode_system(reactions)
    dydt = ode_func(0.0, y)
    assert all(abs(d - e) < 1e-10 for d, e in zip(dydt, expected_dydt)), f"Expected dydt {expected_dydt}, got {dydt}"

def test_create_ode_system_mass_conservation():
    reactions = [
        {
            'reactants': {'A': 1},
            'products': {'B': 1},
            'k_forward': 1.0,
            'k_reverse': 0.5
        }
    ]
    ode_func, species = create_ode_system(reactions)
    assert species == ['A', 'B'], f"Expected species ['A', 'B'], got {species}"
    
    t = 0.0
    y = [1.0, 0.5]  # [A] = 1.0, [B] = 0.5
    dydt = ode_func(t, y)
    assert abs(sum(dydt)) < 1e-10, f"Expected sum(dcdt) = 0 for mass conservation, got {sum(dydt)}"

# ================================= Test solve_ode_system =================================

# Helper to create a simple reaction system for testing
def get_simple_reaction():
    return [
        {
            'reactants': {'A': 1},
            'products': {'B': 1},
            'k_forward': 1.0,
            'k_reverse': 0.0
        }
    ]

# Helper to create ODE function from reactions
def create_ode(reactions):
    def ode_func(t, y):
        dydt = [0.0] * len(y)
        for reaction in reactions:
            # Forward reaction rate
            forward_rate = reaction['k_forward']
            for r, stoich in reaction['reactants'].items():
                idx = species.index(r)
                forward_rate *= y[idx] ** stoich
            # Reverse reaction rate
            reverse_rate = reaction['k_reverse']
            for p, stoich in reaction['products'].items():
                idx = species.index(p)
                reverse_rate *= y[idx] ** stoich
            # Update dydt for reactants and products
            for r, stoich in reaction['reactants'].items():
                idx = species.index(r)
                dydt[idx] -= stoich * (forward_rate - reverse_rate)
            for p, stoich in reaction['products'].items():
                idx = species.index(p)
                dydt[idx] += stoich * (forward_rate - reverse_rate)
        return dydt
    species = list(set(
        r for reaction in reactions
        for r in list(reaction['reactants'].keys()) + list(reaction['products'].keys())
    ))
    return ode_func, species

@pytest.mark.parametrize(
    "reactions, species, initial_conc, t_span, t_eval, first_step, max_step, rtol, atol, method, use_steady_state_event, max_conc, expected, error_msg",
    [
        # Simple irreversible reaction
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True,
                'shape': (2, 50),
                'non_negative': True,
                'mass_conservation': 1.0,
                'tolerance': 1e-5
            },
            None
        ),
        # 2A -> B
        (
            [{'reactants': {'A': 2}, 'products': {'B': 1}, 'k_forward': 1.0, 'k_reverse': 0.0}],
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True, 
                'shape': (2, 50), 
                'non_negative': True
            },
            None
        ),
        # A -> B, B -> C
        (
            [
                {'reactants': {'A': 1}, 'products': {'B': 1}, 'k_forward': 1.0, 'k_reverse': 0.0},
                {'reactants': {'B': 1}, 'products': {'C': 1}, 'k_forward': 0.5, 'k_reverse': 0.0}
            ],
            ['A', 'B', 'C'],
            {'A': 1.0, 'B': 0.0, 'C': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {'success': True, 'shape': (3, 50), 'non_negative': True},
            None
        ),
        # Negative initial concentration
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': -1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'non_negative': True
            },
            None
        ),
        # Invalid t_span
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (1.0, 0.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            None,
            "time span start must be less than end"
        ),
        # Reversible reaction checking equilibrium
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 1.0,
                    'k_reverse': 1.0
                }
            ],
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 10.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True,
                'non_negative': True,
                'mass_conservation': 1.0,
                'equilibrium': {'ratio': 1.0, 'tolerance': 1e-2}
            },
            None
        ),
        # Zero rate constants
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 0.0,
                    'k_reverse': 0.0
                }
            ],
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True,
                'shape': (2, 50),
                'constant_conc': [1.0, 0.0]
            },
            None
        ),
        # Custom t_eval
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            np.linspace(0.0, 1.0, 10),
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True,
                'shape': (2, 10),
                'non_negative': True,
                'mass_conservation': 1.0
            },
            None
        ),
        # Negative first_step
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            -0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            None,
            "first step and max step must be positive"
        ),
        # Missing species in initial_conc
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True,
                'shape': (2, 50),
                'non_negative': True,
                'mass_conservation': 1.0
            },
            None
        ),
        # Large time span
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 100.0),
            None,
            0.01,
            1.0,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True,
                'non_negative': True,
                'mass_conservation': 1.0
            },
            None
        ),
        # Different solver method (RK45)
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'RK45',
            True,
            1e3,
            {
                'success': True,
                'shape': (2, 50),
                'non_negative': True,
                'mass_conservation': 1.0
            },
            None
        ),
        # Invalid rtol
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            -1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            None,
            "rtol and atol must be positive"
        ),
        # Invalid solver method
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'InvalidMethod',
            True,
            1e3,
            None,
            "Invalid solver method. Valid methods are RK45, RK23, DOP853, Radau, BDF, LSODA"
        ),
        # None ode_func
        (
            None,
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            None,
            "ODE function cannot be None"
        ),
        # Negative max_conc
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            -1e3,
            None,
            "max concentration must be positive"
        ),
        # Test steady state event
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 10.0,
                    'k_reverse': 10.0
                }
            ],
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 10.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            1e3,
            {
                'success': True,
                'non_negative': True,
                'steady_state': {'tolerance': 1e-4}
            },
            None
        ),
        # Test max concentration event
        (
            [
                {
                    'reactants': {'A': 1},
                    'products': {'B': 1},
                    'k_forward': 0.0,
                    'k_reverse': 0.0
                }
            ],
            ['A', 'B'],
            {'A': 1000.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            True,
            500.0,
            {
                'success': True,
                'max_conc_violated': True
            },
            None
        ),
        # Disable steady state event
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0, 'B': 0.0},
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            False,
            1e3,
            {
                'success': True,
                'shape': (2, 50),
                'non_negative': True,
                'mass_conservation': 1.0
            },
            None
        ),
    ],
    ids=[
        "simple_irreversible",
        "2A -> B",
        "A -> B, B -> C",
        "negative_initial_conc",
        "invalid_t_span",
        "reversible_equilibrium",
        "zero_rate_constants",
        "custom_t_eval",
        "negative_first_step",
        "missing_species",
        "large_time_span",
        "rk45_solver",
        "invalid_rtol",
        "invalid_method",
        "none_ode_func",
        "negative_max_conc",
        "steady_state_event",
        "max_conc_event",
        "disable_steady_state"
    ]
)
def test_solve_ode_system(reactions, species, initial_conc, t_span, t_eval, first_step, max_step, rtol, atol, method, use_steady_state_event, max_conc, expected, error_msg):
    # Create ode_func if reactions is not None
    ode_func = None
    if reactions is not None:
        ode_func, _ = create_ode(reactions)
        assert set(species) == set(_), f"Expected species {species}, got {_}"

    if error_msg:
        try:
            solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span, t_eval, method, use_steady_state_event, max_conc)
            pytest.fail(f"Expected ValueError with message '{error_msg}' but no exception was raised")
        except ValueError as e:
            assert str(e) == error_msg, f"Expected error message '{error_msg}', got '{str(e)}'"
    else:
        sol = solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span, t_eval, method, use_steady_state_event, max_conc)
        
        if 'success' in expected:
            assert sol.success, "Solver failed to converge"
        if 'shape' in expected:
            assert sol.y.shape[0] == expected['shape'][0], f"Expected species count {expected['shape'][0]}, got {sol.y.shape[0]}"
            assert sol.y.shape[1] <= expected['shape'][1], f"Expected up to {expected['shape'][1]} time points, got {sol.y.shape[1]}"
        if 'non_negative' in expected:
            assert all((sol.y[i, :] >= -1e-10).all() for i in range(sol.y.shape[0])), "Concentrations should be effectively non-negative"
        if 'mass_conservation' in expected:
            total_conc = sum(sol.y[i, :] for i in range(sol.y.shape[0]))
            assert all(abs(total_conc - expected['mass_conservation']) < expected.get('tolerance', 1e-5)), \
                f"Mass conservation violated: expected {expected['mass_conservation']}, got {total_conc}"
        if 'equilibrium' in expected:
            final_ratio = sol.y[1, -1] / sol.y[0, -1] if sol.y[0, -1] != 0 else float('inf')
            assert abs(final_ratio - expected['equilibrium']['ratio']) < expected['equilibrium']['tolerance'], \
                f"Expected equilibrium ratio {expected['equilibrium']['ratio']}, got {final_ratio}"
        if 'constant_conc' in expected:
            for i, conc in enumerate(expected['constant_conc']):
                assert all(abs(sol.y[i, :] - conc) < 1e-5), f"Expected constant concentration {conc} for species {i}"
        if 'steady_state' in expected and use_steady_state_event:
            final_dydt = ode_func(sol.t[-1], sol.y[:, -1])
            assert np.max(np.abs(final_dydt)) < expected['steady_state']['tolerance'], \
                f"Steady state not reached: max |dydt| = {np.max(np.abs(final_dydt))}"
        if 'max_conc_violated' in expected:
            assert np.any(sol.y >= max_conc) or sol.status == 1, \
                f"Expected max concentration {max_conc} to be violated or event triggered"


# ================================= graph2ode =================================

# Helper function to create a bipartite graph for testing
def create_test_graph(species, reactions, edges):
    G = nx.Graph()
    for s in species:
        G.add_node(s, bipartite='species')
    for r in reactions:
        G.add_node(r, bipartite='reactions')
    for edge in edges:
        G.add_edge(edge[0], edge[1], stoich_coeff=edge[2])
    return G

# Test valid cases for graph2ode
@pytest.mark.parametrize(
    "graph, reaction_constants_dict, reaction_orders_dict, y, expected_dydt, expected_species, test_id",
    [
        # Test 1: Single reaction A -> B
        (
            create_test_graph(
                species=['A', 'B'],
                reactions=['r1'],
                edges=[('r1', 'A', -1), ('r1', 'B', 1)]
            ),
            {'r1': (1.0, 0.0)},
            {'r1': {'A': 1, 'B': 1}},
            [1.0, 0.0],  # [A] = 1.0, [B] = 0.0
            [-1.0, 1.0],  # d[A]/dt = -k_f*[A], d[B]/dt = k_f*[A]
            ['A', 'B'],
            "A -> B"
        ),
        # Test 2: Reversible reaction A <=> B
        (
            create_test_graph(
                species=['A', 'B'],
                reactions=['r1'],
                edges=[('r1', 'A', -1), ('r1', 'B', 1)]
            ),
            {'r1': (2.0, 1.0)},
            {'r1': {'A': 1, 'B': 1}},
            [1.0, 0.5],  # [A] = 1.0, [B] = 0.5
            [-(2.0 * 1.0 - 1.0 * 0.5), 2.0 * 1.0 - 1.0 * 0.5],  # d[A]/dt = -(k_f * [A] - k_r * [B]), d[B]/dt = k_f * [A] - k_r * [B]
            ['A', 'B'],
            "A <=> B"
        ),
        # Test 3: Reaction 2A -> B with higher order
        (
            create_test_graph(
                species=['A', 'B'],
                reactions=['r1'],
                edges=[('r1', 'A', -2), ('r1', 'B', 1)]
            ),
            {'r1': (1.0, 0.0)},
            {'r1': {'A': 2, 'B': 1}},  # Order 2 for A
            [2.0, 0.0],  # [A] = 2.0, [B] = 0.0
            [-2 * 1.0 * 2.0**2, 1.0 * 2.0**2],  # d[A]/dt = -2 * k_f * [A]^2, d[B]/dt = k_f * [A]^2
            ['A', 'B'],
            "2A -> B"
        ),
        # Test 4: Two reactions: A -> B, B -> C
        (
            create_test_graph(
                species=['A', 'B', 'C'],
                reactions=['r1', 'r2'],
                edges=[('r1', 'A', -1), ('r1', 'B', 1), ('r2', 'B', -1), ('r2', 'C', 1)]
            ),
            {'r1': (1.0, 0.0), 'r2': (0.5, 0.0)},
            {'r1': {'A': 1, 'B': 1}, 'r2': {'B': 1, 'C': 1}},
            [1.0, 0.5, 0.0],  # [A] = 1.0, [B] = 0.5, [C] = 0.0
            [-1.0 * 1.0, 1.0 * 1.0 - 0.5 * 0.5, 0.5 * 0.5],  # d[A]/dt = -k_f1*[A], d[B]/dt = k_f1*[A] - k_f2*[B], d[C]/dt = k_f2*[B]
            ['A', 'B', 'C'],
            "A -> B, B -> C"
        ),
        # Test 5: A + B <=> C with zero concentration
        (
            create_test_graph(
                species=['A', 'B', 'C'],
                reactions=['r1'],
                edges=[('r1', 'A', -1), ('r1', 'B', -1), ('r1', 'C', 1)]
            ),
            {'r1': (1.0, 0.5)},
            {'r1': {'A': 1, 'B': 1, 'C': 1}},
            [0.0, 1.0, 0.5],  # [A] = 0.0 (-> 1e-20), [B] = 1.0, [C] = 0.5
            [-(1.0 * 1e-20 * 1.0 - 0.5 * 0.5), -(1.0 * 1e-20 * 1.0 - 0.5 * 0.5), 1.0 * 1e-20 * 1.0 - 0.5 * 0.5],
            ['A', 'B', 'C'],
            "A + B <=> C, [A] = 0"
        ),
        # Test 6: Negative concentration
        (
            create_test_graph(
                species=['A', 'B'],
                reactions=['r1'],
                edges=[('r1', 'A', -1), ('r1', 'B', 1)]
            ),
            {'r1': (1.0, 0.0)},
            {'r1': {'A': 1, 'B': 1}},
            [-1.0, 0.0],  # [A] = -1.0 (-> 1e-20), [B] = 0.0 (-> 1e-20)
            [-(1.0 * 1e-20), 1.0 * 1e-20],  # d[A]/dt = -k_f * max([A], 1e-20), d[B]/dt = k_f * max([A], 1e-20)
            ['A', 'B'],
            "A -> B, [A] = -1.0 (-> 1e-20)"
        ),
        # Test 7: Zero rate constants
        (
            create_test_graph(
                species=['A', 'B'],
                reactions=['r1'],
                edges=[('r1', 'A', -1), ('r1', 'B', 1)]
            ),
            {'r1': (0.0, 0.0)},
            {'r1': {'A': 1, 'B': 1}},
            [1.0, 0.5],  # [A] = 1.0, [B] = 0.5
            [0.0, 0.0],  # No reaction progress
            ['A', 'B'],
            "k_forward=0, k_reverse=0"
        ),
    ],
    ids=[
        "A -> B",
        "A <=> B",
        "2A -> B",
        "A -> B, B -> C",
        "A + B <=> C, [A] = 0",
        "A -> B, [A] = -1.0 (-> 0)",
        "k_forward=0, k_reverse=0"
    ]
)
def test_graph2ode_valid_cases(graph, reaction_constants_dict, reaction_orders_dict, y, expected_dydt, expected_species, test_id):
    ode_func, species = graph2ode(graph, reaction_constants_dict, reaction_orders_dict)
    assert species == expected_species, f"Expected species {expected_species}, got {species}"
    dydt = ode_func(0.0, y)
    assert all(abs(d - e) < 1e-10 for d, e in zip(dydt, expected_dydt)), f"Expected dydt {expected_dydt}, got {dydt}"

# Test error cases for empty or invalid graph
@pytest.mark.parametrize(
    "graph, reaction_constants_dict, reaction_orders_dict, error_msg",
    [
        # Empty graph
        (
            nx.Graph(),
            {'r1': (1.0, 0.0)},
            {'r1': {'A': 1, 'B': 1}},
            "No nodes found in the graph"
        ),
        # Graph with no species
        (
            create_test_graph(species=[], reactions=['r1'], edges=[]),
            {'r1': (1.0, 0.0)},
            {'r1': {}},
            "There should be species in the network"
        ),
        # Graph with no reactions
        (
            create_test_graph(species=['A', 'B'], reactions=[], edges=[]),
            {},
            {},
            "There should be reactions in the network"
        ),
    ],
    ids=[
        "empty_graph",
        "no_species",
        "no_reactions"
    ]
)
def test_graph2ode_invalid_graph(graph, reaction_constants_dict, reaction_orders_dict, error_msg):
    with pytest.raises(ValueError, match=error_msg):
        graph2ode(graph, reaction_constants_dict, reaction_orders_dict)

# Test error cases for reaction constants dictionary
@pytest.mark.parametrize(
    "graph, reaction_constants_dict, reaction_orders_dict, error_msg",
    [
        # Not a dictionary
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            [('r1', (1.0, 0.0))],  # List instead of dict
            {'r1': {'A': 1, 'B': 1}},
            "Dictionary of reaction constants is not found"
        ),
        # Invalid tuple
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r1': (1.0,)},  # Single element tuple
            {'r1': {'A': 1, 'B': 1}},
            "One of reaction constants is not a tuple or not a tuple of two elements"
        ),
        # Non-float constant
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r1': (1.0, '0.0')},  # String instead of float
            {'r1': {'A': 1, 'B': 1}},
            "One of reaction constants is not a float"
        ),
        # Mismatch in reaction constants
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r2': (1.0, 0.0)},  # Wrong reaction label
            {'r1': {'A': 1, 'B': 1}},
            "Mismatch in reaction constants"
        ),
    ],
    ids=[
        "not_a_dict",
        "invalid_tuple",
        "non_float_constant",
        "mismatch_reaction_constants"
    ]
)
def test_graph2ode_invalid_reaction_constants(graph, reaction_constants_dict, reaction_orders_dict, error_msg):
    with pytest.raises(ValueError, match=error_msg):
        graph2ode(graph, reaction_constants_dict, reaction_orders_dict)

# Test error cases for reaction orders dictionary
@pytest.mark.parametrize(
    "graph, reaction_constants_dict, reaction_orders_dict, error_msg",
    [
        # Not a dictionary
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r1': (1.0, 0.0)},
            [('r1', {'A': 1, 'B': 1})],  # List instead of dict
            "Dictionary of reaction orders is not found"
        ),
        # Inner not a dictionary
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r1': (1.0, 0.0)},
            {'r1': [('A', 1), ('B', 1)]},  # Inner list instead of dict
            "Dictionary of reaction orders must be a dictionary of dictionaries"
        ),
        # Non-float order
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r1': (1.0, 0.0)},
            {'r1': {'A': '1', 'B': 1}},  # String instead of float
            "One of reaction orders is not a float"
        ),
        # Mismatch in reaction orders keys
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r1': (1.0, 0.0)},
            {'r2': {'A': 1, 'B': 1}},  # Wrong reaction label
            "Mismatch in reaction orders"
        ),
        # Mismatch in species for reaction
        (
            create_test_graph(species=['A', 'B'], reactions=['r1'], edges=[('r1', 'A', -1), ('r1', 'B', 1)]),
            {'r1': (1.0, 0.0)},
            {'r1': {'A': 1}},  # Missing B
            "There should be a reaction order for every reaction and every species participating in that reaction"
        ),
    ],
    ids=[
        "not_a_dict_orders",
        "inner_not_a_dict",
        "non_float_order",
        "mismatch_reaction_orders",
        "mismatch_species_orders"
    ]
)
def test_graph2ode_invalid_reaction_orders(graph, reaction_constants_dict, reaction_orders_dict, error_msg):
    with pytest.raises(ValueError, match=error_msg):
        graph2ode(graph, reaction_constants_dict, reaction_orders_dict)

# Test concentration overflow
@pytest.mark.parametrize(
    "graph, reaction_constants_dict, reaction_orders_dict, y, error_msg",
    [
        (
            create_test_graph(
                species=['A', 'B'],
                reactions=['r1'],
                edges=[('r1', 'A', -1), ('r1', 'B', 1)]
            ),
            {'r1': (1.0, 0.0)},
            {'r1': {'A': 2, 'B': 1}},  # Order 2 for A
            [1e60, 0.0],  # [A] = 1e60, [B] = 0.0, so [A]^2 = 1e120 > 1e100
            "Concentration is too large"
        ),
    ],
    ids=["large_concentration"]
)
def test_graph2ode_concentration_overflow(graph, reaction_constants_dict, reaction_orders_dict, y, error_msg):
    ode_func, species = graph2ode(graph, reaction_constants_dict, reaction_orders_dict)
    with pytest.raises(ValueError, match=error_msg):
        ode_func(0.0, y)

# Test mass conservation
def test_graph2ode_mass_conservation():
    graph = create_test_graph(
        species=['A', 'B'],
        reactions=['r1'],
        edges=[('r1', 'A', -1), ('r1', 'B', 1)]
    )
    reaction_constants_dict = {'r1': (1.0, 0.5)}
    reaction_orders_dict = {'r1': {'A': 1, 'B': 1}}
    ode_func, species = graph2ode(graph, reaction_constants_dict, reaction_orders_dict)
    assert species == ['A', 'B'], f"Expected species ['A', 'B'], got {species}"
    
    t = 0.0
    y = [1.0, 0.5]  # [A] = 1.0, [B] = 0.5
    dydt = ode_func(t, y)
    assert abs(dydt[0] + dydt[1]) < 1e-10, f"Mass conservation violated: d[A]/dt + d[B]/dt = {dydt[0] + dydt[1]}"