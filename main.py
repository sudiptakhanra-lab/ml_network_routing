# main.py
from network.simulator import load_topology, generate_routing_data
from ml.trainer import train_model

# Step 1: Load topology and generate data
G = load_topology('data/sample_network.csv')
#routes, labels = generate_routing_data(G)
X, y = generate_routing_data(G)
train_model(X, y)
# Step 2: Train model
#model = train_model(routes, labels)

print("Model trained. You can now start the API (`api/app.py`) to get predictions.")
