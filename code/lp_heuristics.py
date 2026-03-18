import math
import random

import networkx as nx
import numpy as np
from scipy.sparse import identity
from scipy.sparse.linalg import inv


def get_heuristics(layer_graphs, edges, methods, alpha):
    return [link_score(layer_graphs, method, edges, alpha) for method in methods]


def link_score(layer_graphs, method, test_edges, alpha):
    if method == "MCN":
        return MCN(layer_graphs, test_edges, alpha)
    if method == "MJC":
        return MJC(layer_graphs, test_edges, alpha)
    if method == "MAA":
        return MAA(layer_graphs, test_edges, alpha)
    if method == "MPPR":
        return MPPR(layer_graphs, test_edges, alpha)

    raise ValueError(f"Unknown heuristic: {method}")


def precompute_PPR(layer_graphs, test_edges):
    precomputed_ppr = {layer_id: {} for layer_id in range(len(layer_graphs))}
    for layer_id, layer_graph in enumerate(layer_graphs):
        for x, y, _ in test_edges:
            if x not in precomputed_ppr[layer_id]:
                precomputed_ppr[layer_id][x] = PPR(layer_graph, x)
            if y not in precomputed_ppr[layer_id]:
                precomputed_ppr[layer_id][y] = PPR(layer_graph, y)
    return precomputed_ppr


def compute_MPPR_score(layer_graphs, precomputed_ppr, x, y, l, alpha):
    mppr_score = 0.0
    weight_other_layers = (1 - alpha) / (len(layer_graphs) - 1)
    for layer_id, layer_graph in enumerate(layer_graphs):
        if x in precomputed_ppr[layer_id] and y in precomputed_ppr[layer_id][x]:
            ppr_xy = precomputed_ppr[layer_id][x][y]
        else:
            ppr_xy = PPR(layer_graph, x)[y]

        if y in precomputed_ppr[layer_id] and x in precomputed_ppr[layer_id][y]:
            ppr_yx = precomputed_ppr[layer_id][y][x]
        else:
            ppr_yx = PPR(layer_graph, y)[x]

        ppr_total = ppr_xy + ppr_yx
        if layer_id == l - 1:
            mppr_score += alpha * ppr_total
        else:
            mppr_score += weight_other_layers * ppr_total
    return mppr_score


def MPPR(layer_graphs, test_edges, alpha):
    precomputed_ppr = precompute_PPR(layer_graphs, test_edges)
    return [compute_MPPR_score(layer_graphs, precomputed_ppr, x, y, l, alpha) for (x, y, l) in test_edges]


def compute_MCN_score(layer_graphs, x, y, l, alpha):
    mcn_score = 0.0
    weight_other_layers = (1 - alpha) / (len(layer_graphs) - 1)
    for layer_id, layer_graph in enumerate(layer_graphs):
        cn_layer = CN_index(layer_graph, x, y)
        if layer_id == l - 1:
            mcn_score += alpha * cn_layer
        else:
            mcn_score += weight_other_layers * cn_layer
    return mcn_score


def MCN(layer_graphs, test_edges, alpha):
    return [compute_MCN_score(layer_graphs, x, y, l, alpha) for (x, y, l) in test_edges]


def compute_MJC_score(layer_graphs, x, y, l, alpha):
    mjc_score = 0.0
    weight_other_layers = (1 - alpha) / (len(layer_graphs) - 1)
    for layer_id, layer_graph in enumerate(layer_graphs):
        jc_layer = JC_index(layer_graph, x, y)
        if layer_id == l - 1:
            mjc_score += alpha * jc_layer
        else:
            mjc_score += weight_other_layers * jc_layer
    return mjc_score


def MJC(layer_graphs, test_edges, alpha):
    return [compute_MJC_score(layer_graphs, x, y, l, alpha) for (x, y, l) in test_edges]


def compute_MAA_score(layer_graphs, x, y, l, alpha):
    maa_score = 0.0
    weight_other_layers = (1 - alpha) / (len(layer_graphs) - 1)
    for layer_id, layer_graph in enumerate(layer_graphs):
        aa_layer = AA_index(layer_graph, x, y)
        if layer_id == l - 1:
            maa_score += alpha * aa_layer
        else:
            maa_score += weight_other_layers * aa_layer
    return maa_score


def MAA(layer_graphs, test_edges, alpha):
    return [compute_MAA_score(layer_graphs, x, y, l, alpha) for (x, y, l) in test_edges]


def PPR(G, x):
    personalization = {node: 0 for node in G.nodes()}
    personalization[x] = 1.0
    return nx.pagerank(G, personalization=personalization)


def CN_index(G, x, y):
    if x not in G:
        G.add_node(x)
    if y not in G:
        G.add_node(y)
    return len(list(nx.common_neighbors(G, x, y)))


def JC_index(G, x, y):
    if x not in G:
        G.add_node(x)
    if y not in G:
        G.add_node(y)
    cn = len(list(nx.common_neighbors(G, x, y)))
    if cn == 0:
        return 0.0
    return cn / (G.degree(x) + G.degree(y) - cn)


def AA_index(G, x, y):
    if x == y:
        return 0.0
    if x not in G:
        G.add_node(x)
    if y not in G:
        G.add_node(y)
    aa = 0.0
    for w in nx.common_neighbors(G, x, y):
        deg = nx.degree(G, w)
        if deg > 1:
            aa += 1 / math.log(deg)
    return aa


# Kept for completeness if you later enable MKatz-based heuristics
def precompute_katz_index_matrix(layer_graphs, beta=0.005):
    katz_matrices = []
    for layer_graph in layer_graphs:
        A = nx.adjacency_matrix(layer_graph).tocsc()
        I = identity(A.shape[0], format="csc")
        katz_matrix = inv(I - beta * A) - I
        katz_matrices.append(katz_matrix)
    return katz_matrices


def sample_negative_edges_efficient(G, num_samples):
    nodes = list(G.nodes)
    sampled_negative_edges = set()
    while len(sampled_negative_edges) < num_samples:
        u, v = random.sample(nodes, 2)
        if not G.has_edge(u, v) and not G.has_edge(v, u):
            sampled_negative_edges.add((u, v))
    return sampled_negative_edges

