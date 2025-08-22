import networkx as nx
import pandas as pd
import numpy as np
import random


def load_topology(csv_path):
    df = pd.read_csv(csv_path)
    G = nx.Graph()
    for _, row in df.iterrows():
        G.add_edge(row['node1'], row['node2'], latency=row['latency'])
    return G


def generate_training_data(G, n_samples_per_pair=20, random_state=42, noise_level=0.3):
    np.random.seed(random_state)
    nodes = sorted(G.nodes())
    all_edges = sorted(G.edges())
    X, y = [], []

    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            for _ in range(n_samples_per_pair):
                # Simulate perturbed latencies for all edges
                perturbed_latencies = {}
                for edge in all_edges:
                    original = G[edge[0]][edge[1]]['latency']
                    perturbed = max(1, original + np.random.normal(0, noise_level))
                    # USE CORRECT STRING KEYS
                    key1 = f"{edge},{edge[1]}"
                    key2 = f"{edge[1]},{edge}"
                    perturbed_latencies[key1] = perturbed
                    perturbed_latencies[key2] = perturbed  # symmetric keys

                congested = np.random.choice([0, 1], p=[0.9, 0.1])
                
                # Build temporary graph with perturbed latencies
                G_temp = nx.Graph()
                G_temp.add_nodes_from(G.nodes())  # Add nodes explicitly
                for edge in all_edges:
                    key = f"{edge},{edge[1]}"
                    # UNPACK EDGE TUPLE PROPERLY HERE
                    G_temp.add_edge(edge, edge[1], latency=perturbed_latencies[key])

                # Generate feature vector using perturbed latencies
                features = get_feature_vector(G, src, dst, edge_latencies=perturbed_latencies)
                
                # Compute ground-truth shortest path using latency weights
                try:
                    if not congested:
                        path = nx.shortest_path(G_temp, src, dst, weight='latency')
                    else:
                        path = nx.shortest_path(G_temp, src, dst)
                except nx.NetworkXNoPath:
                    path = [src]  # fallback when no path exists

                X.append(features)
                y.append(str(path))  # Store path as string label

    return np.array(X), np.array(y)


def get_feature_vector(G, src, dst, edge_latencies=None):
    all_edges = sorted(G.edges())
    feature_vector = []
    for edge in all_edges:
        key1 = f"{edge},{edge[1]}"
        key2 = f"{edge[1]},{edge}"
        if edge_latencies and key1 in edge_latencies:
            lat = edge_latencies[key1]
        elif edge_latencies and key2 in edge_latencies:
            lat = edge_latencies[key2]
        else:
            lat = G[edge[0]][edge[1]]['latency'] if G.has_edge(*edge) else 0
        feature_vector.append(lat)
    node_list = sorted(G.nodes())
    feature_vector.append(node_list.index(src))
    feature_vector.append(node_list.index(dst))
    return feature_vector


if __name__ == "__main__":
    G = load_topology("data/sample_network.csv")
    X, y = generate_training_data(G, n_samples_per_pair=10)
    print(f"Generated X shape: {X.shape}")
    print(f"Sample input: {X}")
    print(f"Sample label: {y}")
