from rxn_network_generator import generate_random_rxn_network, remove_isolated_species, regenerate_until_connected, generate_random_network_fixed_num_rxns
from stoichiometric_matrix import generate_stoichiometric_matrix
from visualizer import draw_reaction_graph, print_graph
from readwrite import save_network
import networkx as nx
import pickle
import json
from networkx.readwrite import json_graph

from analysis import count_nodes_and_stoichiometries, species_in_reactions

# num_species = 10
# num_species = 6

# Stoichiometric matrix: each row is a vector of the length = num_species, its elements are stoichiometric coefficients
# Different rows - different reactions
# stoichiometric_matrix = generate_stoichiometric_matrix(num_species)

# G = generate_random_rxn_network(stoichiometric_matrix, p=0.004)
# remove_isolated_species(G)

# G = regenerate_until_connected(generate_random_network_fixed_num_rxns, stoichiometric_matrix, 5)
# G, numb_attempts = regenerate_until_connected(generate_random_network_fixed_num_rxns, stoichiometric_matrix, 3)

# G = nx.read_gml("tst_nets/10__3527_10492_10970_12430_14987_15760.gml")
# G = nx.read_gml("tst_nets/6__179_362_551_988.gml")
# G = nx.read_gml("tst_nets/n0.gml")
# G = nx.read_gml("tst_nets/n_bad.gml")
# G = nx.read_gml("tst_nets/n_bad1.gml")
# G = nx.read_gml("tst_nets/a0.gml")
# G = nx.read_gml("tst_nets/a1.gml")
# G = nx.read_gml("tst_nets/a2.gml")
# G = nx.read_gml("tst_nets/a3.gml")
# G = nx.read_gml("tst_nets/a4.gml")
# G = nx.read_gml("tst_nets/a5.gml")
# G = nx.read_gml("tst_nets/a6.gml")
# G = nx.read_gml("tst_nets/a7.gml")

# G = nx.read_gml("tst_nets/n_switch.gml")
# G = nx.read_gml("../valid_nets/12__6381_18275_20318_20658_22989_47038_53974.gml")
# G = nx.read_gml("C:/sumerian/valid_nets/6__0_12_876.gml")
# G = nx.read_gml("C:/sumerian/valid_nets/6__0_48_435.gml")
# G = nx.read_gml("C:/sumerian/valid_nets/6__250_453_571_824.gml")
# G = nx.read_gml("tst_nets/10__3527_10492_10970_12430_14987_15760.gml")

# G = nx.read_gml("loops/6__0_40_137_429_591_824.gml")
# G = nx.read_gml("loops/6__0_136_226_345_433_536_586_937.gml")
# G = nx.read_gml("loops/6__100_403_454_479_613_810_1086.gml")

# G = nx.read_gml("../valid_nets/6__19_48_170_193.gml")

# G = nx.read_graphml("tst_nets/6__179_362_551_988.graphml")

# with open("tst_nets/6__179_362_551_988.json", "r") as f:
# 	data = json.load(f)
# 	G = json_graph.node_link_graph(data, edges="edges")

# with open("tst_nets/6__179_362_551_988.pkl", "rb") as f:
# 	G = pickle.load(f)
# with open("tst_nets/6__282_799_1110.pkl", "rb") as f:
#   G = pickle.load(f)

# gmldir = "../valid_nets"
# gmlfile = "12__6381_18275_20318_20658_22989_47038_53974"
# gmlfile = "6__0_12_876"
# gmlfile = "12__9378_22270_43855_53761"
# gmlfile = "10__10948_15720_16031_17000"
# gmlfile = "8__2646_2931_3472_4972"
# gmlfile = "6__802_940_976"
# gmlfile = "6__703_726_793_1027"
# gmlfile = "6__152_621_634_1065"
# gmlfile = "6__31_46_735_891"
# gmlfile = "10__9169_10166_11145_11977_16032"
# gmlfile = "7__252_423_896_1962_2052_2278_2531"
# gmlfile = "6__219_344_956"
# gmlfile = "8__354_606_1374_2180_2271_3409_5472"
# gmlfile = "7__66_924_1201"
# gmlfile = "8__214_3177_3406_3657"
# gmlfile = "10__705_2061_2211_6450_11373_12948_16262_17588"
# gmlfile = "6__425_617_777"
# gmlfile = "7__163_653_971_1198"
# gmlfile = "15__59341_100610_135631_151832_152919_161824"
# gmlfile = "9__233_793_1101_4197_7334_7352"
# gmlfile = "6__364_393_440_721"
# gmlfile = "7__189_216_1185_1497_1648"
# gmlfile = "9__546_3214_4291_5943_9604"
# gmlfile = "8__1065_1597_2075_2468_4210"
# gmlfile = "6__178_398_479_772"
# gmlfile = "6__53_288_710"
# gmlfile = "6__114_407_658"
# gmlfile = "6__13_460_557_830"
# gmlfile = "6__208_237_287_454_667_832"
# gmlfile = "7__1621_1808_1996_2577"
# gmlfile = "9__1814_2983_5419_8134_8367_8655"
# gmlfile = "8__125_2221_2487_3654_5313"
# gmlfile = "6__261_967_1000"
# gmlfile = "6__18_205_720_1023"
# gmlfile = "6__250_453_571_824"
# gmlfile = "6__19_48_170_193"
# gmlfile = "13__8577_8883_74350_78905"
# gmlfile = "15__52040_62275_105312"
# gmlfile = "7__1571_1768_1914"

# 2 reactants, 2 products, non-switchable
# gmlfile = "10__10041_18096"
# gmlfile = "10__7516_13446"
# gmlfile = "10__928_6826_12372"
# gmlfile = "12__11418_12611_29626_48376_50590"
# gmlfile = "13__12901_33917_57555_59743"
# gmlfile = "13__9263_20438_28764_33979_39396"
# gmlfile = "15__28677_65774_75350_119928_137241_148146"
# gmlfile = "8__162_1854_2863"
# gmlfile = "8__2993_4072_4208"
# gmlfile = "8__377_2047_3257"
# gmlfile = "9__1459_2997_7886"
# gmlfile = "9__3221_3226_7726"
# gmlfile = "9__4507_5161_8425_9589"
# gmlfile = "9__4558_4972_5433"

# smallest non-switchable 2 reactants
# gmlfile = "6__418_520_765"
# gmlfile = "6__55_451_476"
# gmlfile = "10__10041_18096"
# gmlfile = "10__1745_16876"

# smallest switchable 5 species
# gmlfile = "6__1005_1055"
# gmlfile = "6__101_185"
# gmlfile = "6__10_282"

# smallest switchable 4 species
# gmlfile = "6__101_1066"
# gmlfile = "6__108_1042"
# gmlfile = "6__108_187"
# gmlfile = "6__108_267"
# gmlfile = "6__108_304"
# gmlfile = "6__10_50"
# gmlfile = "6__114_1024"
# gmlfile = "6__114_250"
# gmlfile = "6__114_469"
# gmlfile = "6__169_255"

# smallest non-switchable 1 reactant
# gmlfile = "10__100"

# smallest switchable 1 reactant 3 species
# gmlfile = "6__0_10"
# gmlfile = "6__1017_1066"
# gmlfile = "6__10_1076"

# smallest non-switchable 1 reactant 4 species
# gmlfile = "6__0_179"
# gmlfile = "6__1009_1079"
# gmlfile = "6__108_201"
# gmlfile = "6__108_212"
# gmlfile = "6__114_134"
# gmlfile = "6__114_147"
# gmlfile = "6__114_285"
# gmlfile = "6__24_40_111"
# gmlfile = "6__26_32_67"
# gmlfile = '6__10_50'

# smallest switchable 3 reactants
# gmlfile = '10__10258_10317'
# gmlfile = '12__43657_53558'
# gmlfile = '6__107_229'

# non-switchable 3 reactants
# gmlfile = '12__34772_49385_54138'
# gmlfile = '12__7914_15898_34195'


# topologies
gmldir = r"C:/sumerian/valid_nets"

# gmlfile = "6__114_362_702_768_895"
# gmlfile = "6__328_938_1019_1094"

# a
# gmlfile = "6__101_569_811_1072"

# b
# gmlfile = "6__186_264_315_735_780_878"

# c
# gmlfile = "6__84_719_876_892"


# d
# gmlfile = "6__67_298_405_889" # valid

# e
# gmlfile = "6__104_613_860_981"

# f
# gmlfile = "6__16_55_341_605"

# g
# gmlfile = "6__149_231_252_429_852"

# h
# gmlfile = "6__212_426_663_725"

# suggestion: use only a, b, d, g


# after mass viol

# ============ 2 reactants ============

# gmlfile = "6__0_24_107_558_829"
# gmlfile = "6__100_388_764_887"
# gmlfile = "6__109_162_357_466"
# gmlfile = "6__121_492_940_1024"
# gmlfile = "6__166_724_808"
# gmlfile = "6__168_196_427_763"
# gmlfile = "6__168_634_1018"
# gmlfile = "6__219_860_996_1041"
# gmlfile = "6__244_297_626_692_1059"
# gmlfile = "6__280_564_716_772_1061"
# gmlfile = "6__286_556_918"
# gmlfile = "6__298_523_552_730"
# gmlfile = "6__33_470_703_1107"
# gmlfile = "6__54_354_583"
# gmlfile = "6__56_167_466_1076"
# gmlfile = "6__67_204_596"
# gmlfile = "6__258_260_378" 
# gmlfile = "10__1535_5359_6955_8827_9549_12599_13495_18813"
# gmlfile = "6__19_409_700_1035"

# gmlfile = "7__81_374_2289"

# triv
# gmlfile = "6__152_469_632"
# gmlfile = "6__0_215"
# gmlfile = "6__1004_1127"
# gmlfile = "6__100_191" # 133
# gmlfile = "6__101_1066"  # 186
# gmlfile = "6__101_159"
# gmlfile = "6__101_196" # 228
# gmlfile = "6__108_304" # 392 
gmlfile = "6__109_184" # 465 ***
# gmlfile = "6__114_1024" 
# gmlfile = "6__114_1026" 
# gmlfile = "6__114_250"
# gmlfile = "6__114_469" 
# gmlfile = "6__133_345"
# gmlfile = "6__143_376" 
# gmlfile = "6__169_500" 


# ============ 1 reactant ============

# gmlfile = "6__0_265_340_389_848"
# gmlfile = "6__100_331_504_696_976"
# gmlfile = "6__103_459_597"
# gmlfile = "6__104_210_951"
# gmlfile = "6__113_177_703_869_973"
# gmlfile = "6__117_156_754_940"
# gmlfile = "6__118_246_327_769"
# gmlfile = "6__12_100_1065"
# gmlfile = "6__131_412_575_861"
# gmlfile = "6__13_173_486_893_1029"
# gmlfile = "6__150_360_458_778_989_1022"
# gmlfile = "6__182_234_465_996"
# gmlfile = "6__188_275_546_712_898"
# gmlfile = "6__257_724_736_821_1001"
# gmlfile = "6__31_196_400_479_865"
# gmlfile = "6__358_728_957"
# gmlfile = "6__362_457_855_1053_1069"
# gmlfile = "6__39_495_905_1122_1126"
# gmlfile = "6__42_373_549_640_875"
# gmlfile = "6__45_875_1026_1122"
# gmlfile = "6__480_655_756_874"
# gmlfile = "6__534_675_694_828_829"
# gmlfile = "6__59_681_717_903_912"
# gmlfile = "6__87_148_699_728_1004"
# gmlfile = "6__95_149_379_939_950"
# gmlfile = "6__97_467_654_893_1001"
# gmlfile = "7__143_304_1159_1373_1747"
# gmlfile = "7__474_1141_1624_1866_2524"
# gmlfile = "7__593_887_1322_1750_2278"
# gmlfile = "7__659_1882_2127"

# gmlfile = "6__267_382_433_543"
# gmlfile = "7__204_1771_2256_2306"
# gmlfile = "7__581_857_1017_1338_2156"
# gmlfile = ""

# ============ 3 reactants ============
# gmlfile = "10__1018_1469_2346_5255_7205"
# gmlfile = "10__138_6447_8665_13080_19070"
# gmlfile = "6__136_1023_1026"
# gmlfile = "12__6303_18477_19790_22098_23175_25461_36359_41557_48943_51201"





# ================== yields big =================
gmldir = r"C:/sumerian/netsmp/valid_nets"
# gmldir = r"C:/sumerian/netsmp/valid_nets34"
# gmlfile = '15__8993_10100_17979_20693_46855_47543_56626_72242_119612_138438_139772_143070_155588'


# Galymzhan
# gmlfile = "8__86_1379_2014_4063_4860" # A)
# gmlfile = "7__363_1880_1891_2134" # B)
# gmlfile = "7__453_672_818" # C)
# gmlfile = "10__2693_4499_5487_8752_13148_17066" # D)

# 1D
# gmlfile = "6__6_339_379_1042" # A)
# gmlfile = "6__7_239_415_918"  # B)
# gmlfile = "6__13_382_433_568" # C)
# gmlfile = "6__236_608_808"    # D)

# ============ 2 reactants ============

# gmlfile = "6__109_184"          # 1
# gmlfile = "6__35_389_481_1118"  # 2
# gmlfile = "6__60_142_585"       # 3
gmlfile = "6__91_385_809_1093"  # 4

G = nx.read_gml(gmldir+"/"+gmlfile+".gml")

network_code = G.graph['network_code']
print('network code', network_code)

# save_network(G, 'tst_nets/'+network_code, 'gml', 'graphml', 'json', 'pkl')

print_graph(G)

G_reactions, G_species, G_stoich, G_total_pos, G_total_neg = count_nodes_and_stoichiometries(G)

G_num_species, G_species_degrees, G_min_deg, G_max_deg, G_med_deg, G_mod_deg = species_in_reactions(G)

print('---------------')
print('Reactions:', G_reactions, 'species:', G_species)
for key, value in sorted(G_stoich.items()):
    print(f"{key}:, {value}")
print(f"pos: {G_total_pos}, neg: {G_total_neg}")

print('---------------')
print('species:', G_num_species)
for key, value in sorted(G_species_degrees.items()):
    print(f"{key}:, {value}")
print(f"degree min: {G_min_deg}, max: {G_max_deg}, median: {G_med_deg}, mode: {G_mod_deg}, ")

draw_reaction_graph(G)
# draw_reaction_graph(G, reactants=['s1', 's2', 's3'], products=['s5', 's6'], 
#     species_labels={'s1': 'A', 's2': 'B', 's3': 'C', 's5': 'D', 's6': 'E', })

# draw_reaction_graph(G, reactants=['s3', 's4'], products=['s1', 's5'])
# draw_reaction_graph(G, reactants=['s2', 's3'], products=['s4', 's5'])

# a
# draw_reaction_graph(G, reactants=['s3', 's4'], products=['s1', 's2'])

# b
# draw_reaction_graph(G, reactants=['s1', 's3'], products=['s2', 's4'])

# c
# draw_reaction_graph(G, reactants=['s1', 's5'], products=['s2', 's6'])

# d
# draw_reaction_graph(G, reactants=['s1', 's3'], products=['s2', 's4'])

# e
# draw_reaction_graph(G, reactants=['s1', 's5'], products=['s2', 's3'])

# f
# draw_reaction_graph(G, reactants=['s1', 's3'], products=['s4', 's6'])

# g
# draw_reaction_graph(G, reactants=['s1', 's2'], products=['s3', 's6'])

# h
# draw_reaction_graph(G, reactants=['s3', 's5'], products=['s1', 's6'])