import matplotlib.pyplot as plt
import numpy as np

def plot_conc_time(sol, species, show=True, filename=None):
    """
    Plot concentration vs. time.
    
    Parameters:
    - sol: solution object from solve_ivp
    - species: list of species names
    - filename: Optional string, if provided, save figure to this file
    """
    plt.figure(figsize=(10, 6))
    for i, sp in enumerate(species):
        plt.plot(sol.t, sol.y[i], label=f'[{sp}]')
    plt.xlabel('Time')
    plt.ylabel('Concentration')
    plt.title('Concentration Profiles for the Reaction Network')
    plt.legend()
    plt.grid(True)

    if filename is not None:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
        
    plt.close()

def conc_csv(sol, species, csvfile):
    """
    Save concentration vs. time arrays to a csv file
    
    Parameters:
    - sol: solution object from solve_ivp
    - species: list of species names
    - csvfile: csv file where to save concentrations and time
    """

    data = np.column_stack((sol.t, sol.y.T))
    header = 'time,' + ','.join(f'{sp}' for sp in species)
    np.savetxt(csvfile, data, delimiter=',', header=header, fmt='%.6f')
    