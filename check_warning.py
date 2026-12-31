"""Usage: python check_warning.py SWITCH.csv DEAD.csv   (keep next to remove_dead_crns.py)"""
import sys
import pandas as pd
from remove_dead_crns import network_name, species_set

switch = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
dead = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)

dead_rows = {(network_name(n), int(r)) for n, r in zip(dead.network, dead.row)}
kept_pairs = set()
for n, i, s in zip(switch.filebase, switch.crn_index, switch.reactants):
    if (network_name(n), int(float(i))) not in dead_rows:  # add "- 1" to i if counting from 1
        kept_pairs.add((network_name(n), species_set(s)))

explained, unexplained = 0, []
for r in dead.itertuples():
    pair = (network_name(r.network), species_set(r.substrates))
    if pair not in kept_pairs:
        continue
    if any(float(k) == 0 for k in (r.kf + ";" + r.kb).split(";")):
        explained += 1
    else:
        unexplained.append((r.network, r.row, r.substrates))

print("Explained by a zero rate constant:", explained)
print("NOT explained:", len(unexplained))
for item in unexplained[:5]:
    print("  ", item)
