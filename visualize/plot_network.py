import matplotlib.pyplot as plt
import networkx as nx
from network.simulator import load_topology

def plot_topology(csv_path):
    G = load_topology(csv_path)
    nx.draw(G, with_labels=True, node_color='lightblue', edge_color='orange')
    plt.title("Network Topology")
    plt.show()

if __name__ == "__main__":
    plot_topology("data/sample_network.csv")
