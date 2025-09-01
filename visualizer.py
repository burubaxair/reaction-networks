import matplotlib.pyplot as plt


def plot_conc_time(sol, species):
    """
    Plot concentration vs. time.
    
    Parameters:
    - sol: solution object from solve_ivp
    - species: list of species names
    """
    plt.figure(figsize=(10, 6))
    for i, sp in enumerate(species):
        plt.plot(sol.t, sol.y[i], label=f'[{sp}]')
    plt.xlabel('Time')
    plt.ylabel('Concentration')
    plt.title('Concentration Profiles for the Reaction Network')
    plt.legend()
    plt.grid(True)
    plt.show()