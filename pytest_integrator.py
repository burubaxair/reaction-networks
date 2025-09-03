import pytest
import numpy as np
from scipy.integrate import solve_ivp
from integrator import elementary_reaction, create_ode_system, solve_ode_system 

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
# def test_solve_ode_system_simple():
#     reactions = [
#         {
#             'reactants': {'A': 1},
#             'products': {'B': 1},
#             'k_forward': 1.0,
#             'k_reverse': 0.0
#         }
#     ]
#     ode_func, species = create_ode_system(reactions)
#     initial_conc = {'A': 1.0, 'B': 0.0}
#     t_span = (0.0, 1.0)
#     sol = solve_ode_system(ode_func, species, initial_conc, first_step=0.01, max_step=0.1, rtol=1e-6, atol=1e-8, t_span=t_span)
    
#     assert sol.success, "Solver failed to converge"
#     assert sol.y.shape == (2, 200), f"Expected shape (2, 200), got {sol.y.shape}"
#     assert all(sol.y[0, :] >= 0), "Concentrations should be non-negative"
#     assert all(sol.y[1, :] >= 0), "Concentrations should be non-negative"
#     # Check conservation: [A] + [B] ≈ 1.0
#     total_conc = sol.y[0, :] + sol.y[1, :]
#     assert all(abs(total_conc - 1.0) < 1e-5), "Mass conservation violated"

# def test_solve_ode_system_invalid_initial_conc():
#     reactions = [
#         {
#             'reactants': {'A': 1},
#             'products': {'B': 1},
#             'k_forward': 1.0,
#             'k_reverse': 0.0
#         }
#     ]
#     ode_func, species = create_ode_system(reactions)
#     initial_conc = {'A': -1.0, 'B': 0.0}  # Negative concentration
#     t_span = (0.0, 1.0)
#     sol = solve_ode_system(ode_func, species, initial_conc, first_step=0.01, max_step=0.1, rtol=1e-6, atol=1e-8, t_span=t_span)
#     assert all(sol.y[0, :] >= 0), "Negative initial concentration should be handled (non-negative output)"

# def test_solve_ode_system_invalid_t_span():
#     reactions = [
#         {
#             'reactants': {'A': 1},
#             'products': {'B': 1},
#             'k_forward': 1.0,
#             'k_reverse': 0.0
#         }
#     ]
#     ode_func, species = create_ode_system(reactions)
#     initial_conc = {'A': 1.0, 'B': 0.0}
#     t_span = (1.0, 0.0)  # Invalid: t_start > t_end
#     with pytest.raises(ValueError, match="t_span must have t_start < t_end"):
#         solve_ode_system(ode_func, species, initial_conc, first_step=0.01, max_step=0.1, rtol=1e-6, atol=1e-8, t_span=t_span)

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

@pytest.mark.parametrize(
    "reactions, species, initial_conc, t_span, t_eval, first_step, max_step, rtol, atol, method, expected, error_msg",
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
            {
                'success': True,
                'shape': (2, 200),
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
            {
                'success': True, 
                'shape': (2, 200), 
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
            {'success': True, 'shape': (3, 200), 'non_negative': True},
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
            None,
            "t_span must have t_start < t_end"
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
            {
                'success': True,
                'shape': (2, 200),
                'non_negative': True,
                'mass_conservation': 1.0,
                'equilibrium': {'ratio': 1.0, 'tolerance': 1e-2}  # [B]/[A] ≈ k_f/k_r = 1.0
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
            {
                'success': True,
                'shape': (2, 200),
                'constant_conc': [1.0, 0.0]  # Concentrations should not change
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
            {
                'success': True,
                'shape': (2, 10),  # Matches t_eval length
                'non_negative': True,
                'mass_conservation': 1.0
            },
            None
        ),
        # Positive first_step and max_step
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
            None,
            "first_step and max_step must be positive"
        ),
        # Missing species in initial_conc
        (
            get_simple_reaction(),
            ['A', 'B'],
            {'A': 1.0},  # Missing 'B'
            (0.0, 1.0),
            None,
            0.01,
            0.1,
            1e-6,
            1e-8,
            'LSODA',
            {
                'success': True,
                'shape': (2, 200),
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
            {
                'success': True,
                'shape': (2, 200),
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
            {
                'success': True,
                'shape': (2, 200),
                'non_negative': True,
                'mass_conservation': 1.0
            },
            None
        ),
        # Invalid rtol (negative)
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
            None,
            "rtol and atol must be positive"
        ),
        # Unsupported solver method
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
            None,
            "Invalid solver method: InvalidMethod. Must be one of \\['BDF', 'DOP853', 'LSODA', 'RK23', 'RK45', 'Radau'\\]"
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
        "positive-first_and_max_steps",
        "missing_species",
        "large_time_span",
        "rk45_solver",
        "invalid_rtol",
        "invalid_method"
    ]
)
def test_solve_ode_system(reactions, species, initial_conc, t_span, t_eval, first_step, max_step, rtol, atol, method, expected, error_msg):
    # Create ode_func if no error is expected
    ode_func = None
    if error_msg is None:
        ode_func, _ = create_ode_system(reactions)
        assert set(species) == set(_), f"Expected species {species}, got {_}"

    if error_msg:
        with pytest.raises(ValueError, match=error_msg):
            solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span, t_eval, method)
    else:
        sol = solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span, t_eval, method)
        
        if 'success' in expected:
            assert sol.success, "Solver failed to converge"
        if 'shape' in expected:
            assert sol.y.shape == expected['shape'], f"Expected shape {expected['shape']}, got {sol.y.shape}"
        if 'non_negative' in expected:
            # Allow small negative values within numerical tolerance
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

