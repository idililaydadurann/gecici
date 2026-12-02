import igraph as ig
import networkx as nx
import pandas as pd
import numpy as np
import json
from collections import Counter
import matplotlib.pyplot as plt
import argparse
import os
import random
# Peripheral python modules
import argparse
from collections import Counter
import json

# python external libraries
import numpy as np
import pandas as pd
import networkx as nx
from networkx.readwrite import json_graph as nx_json
from pathlib import Path
from itertools import islice

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
seed = 42
set_seed(seed)


parser=argparse.ArgumentParser(description="Algortihm computing random walk with restarts (RWR) against 1000 random networks")


parser.add_argument('--interactome', type=argparse.FileType('r'), required=True, help= "input interactome file")
parser.add_argument("--initial_nodes", type=argparse.FileType('r'), required=True)
parser.add_argument("--iteration", type=int , default= 1000)


args=parser.parse_args()
your_graphml_path=args.interactome
filtered_patient_genes_path=args.initial_nodes 

barcode = Path(filtered_patient_genes_path.name).stem


iteration_count=args.iteration 

G_ig = ig.read(your_graphml_path, format="graphml")
filtered_patient_genes = filtered_patient_genes_path.read()
filtered_patient_genes = filtered_patient_genes.split("\n")
G_patient = G_ig.copy() 
n_rewires = G_ig.ecount() 
graph_nodes=G_patient.vs["id"]
number_of_nodes=G_patient.vcount()
reset_vertex=np.zeros(number_of_nodes)

pat_gen_list_encoded=[] 

target_indices = [v.index for v in G_ig.vs.select(id_in=filtered_patient_genes)]


for j in G_ig.vs.select(id_in=filtered_patient_genes):
        reset_vertex[j.index]=1  
        pat_gen_list_encoded.append(j.index)    


empirical_values={}
pvalues={}
for i in G_ig.vs:
    pvalues[i["id"]]=0.0
    empirical_values[i["id"]]=0.0

pagerank=np.array(G_ig.personalized_pagerank(reset=reset_vertex,directed=False, damping=0.85))

pagerank_dict = {G_ig.vs[i]["id"]: float(score) for i, score in enumerate(pagerank)}
pagerank_dict = dict(sorted(pagerank_dict.items(), key=lambda x: x[1], reverse=True))


for k, v in islice(pagerank_dict.items(), 20):
    print(k, v)


for i in enumerate(graph_nodes): 
    empirical_values[graph_nodes[i[0]]]=pagerank[i[0]]

for k in range(iteration_count):
    G_patient.rewire(n_rewires)
    prandom=np.array(G_patient.personalized_pagerank(reset=reset_vertex,directed=False))

    for i in enumerate(graph_nodes): #rewired graph also have the same name sequence

        if empirical_values[i[1]]>prandom[i[0]]:
            pvalues[i[1]]+=1 

rwr_gene_list=[]
cutoff= iteration_count - iteration_count*0.01  
for genes,values in pvalues.items():
    if pvalues[genes]>=cutoff: 
        print(pvalues[genes])
        rwr_gene_list.append(genes)
    else:
        continue

vertex_indices = [G_ig.vs.find(id=name).index for name in rwr_gene_list]
g_sub=G_ig.induced_subgraph(vertex_indices,implementation='auto')
components = g_sub.connected_components(mode='weak')
count=Counter(components.membership)

max__=max(count, key=count.get)
list_of_largest=[g_sub.vs()[i]["id"] for i,m in enumerate(components.membership) if m==max__]

vertex_indices = [G_ig.vs.find(id=name).index for name in list_of_largest] + pat_gen_list_encoded 
g_sub=G_ig.induced_subgraph(vertex_indices,implementation='auto')
edges_list = [list(edge.tuple) for edge in g_sub.es]
sub_names = g_sub.vs["id"]
edges_named = [[sub_names[e.source], sub_names[e.target]] for e in g_sub.es]
initial_set = set(filtered_patient_genes)
nodes_named = [
    {"id": name, "is_initial": ("initial node" if name in initial_set else "non-initial node")}
    for name in sub_names]
json_data = {
    "nodes": nodes_named,
    "edges": edges_named}

working_dir="/rwr/rwr_patient_graphs_perm"
output_json_path=os.path.join(working_dir, f"{barcode}.json")

output_json_path = os.path.join(working_dir, f"{barcode}.json")
with open(output_json_path, "w") as json_file:
    json.dump(json_data, json_file, indent=4)



top_names = list(pagerank_dict)[:len(sub_names)]
vertex_indices_noperm = [G_ig.vs.find(id=name).index for name in top_names]
g_sub_noperm=G_ig.induced_subgraph(vertex_indices_noperm,implementation='auto')

edges_list = [list(edge.tuple) for edge in g_sub_noperm.es]
sub_names = g_sub_noperm.vs["id"]
edges_named = [[sub_names[e.source], sub_names[e.target]] for e in g_sub_noperm.es]


initial_set = set(filtered_patient_genes)

nodes_named = [
    {"id": name, "is_initial": ("initial node" if name in initial_set else "non-initial node")}
    for name in sub_names]

json_data = {
    "nodes": nodes_named,
    "edges": edges_named}



working_dir="/rwr/rwr_patient_graphs_noperm"
os.makedirs(working_dir, exist_ok=True)
output_json_path=os.path.join(working_dir, f"{barcode}_noperm.json")


with open(output_json_path, "w") as json_file:
    json.dump(json_data, json_file, indent=4)

