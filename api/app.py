from flask import Flask, request, jsonify
import joblib
import numpy as np
from network.simulator import load_topology, get_feature_vector
import traceback

app = Flask(__name__)

# Load network graph and model artifacts
G = load_topology('data/sample_network.csv')
model = joblib.load('ml/model.pkl')
label_encoder = joblib.load('ml/label_encoder.pkl')

@app.route('/predict_route', methods=['POST'])
def predict():
    print("Received request:", request.json)

    try:
        data = request.json
        src = data['src']
        dst = data['dst']
        # Optional: client can override edge latencies via 'latencies' dictionary
        edge_latencies = data.get('latencies', None)

        # Build feature vector for model input
        features = get_feature_vector(G, src, dst, edge_latencies=edge_latencies)
        features = np.array(features).reshape(1, -1)

        # Predict label index and decode to path string
        pred_label_idx = model.predict(features)[0]
        pred_path_str = label_encoder.inverse_transform([pred_label_idx])

        # Convert string representation of list back to Python list
        import ast
        pred_path_str = label_encoder.inverse_transform([pred_label_idx])
        #pred_path_str_item = pred_path_str if isinstance(pred_path_str, (list, np.ndarray)) else pred_path_str
        #pred_path_str_item = pred_path_str if hasattr(pred_path_str, '__getitem__') else pred_path_str
        if hasattr(pred_path_str, "__getitem__") and len(pred_path_str) > 0:
            pred_path_str_item = pred_path_str[0]
        else:
            pred_path_str_item = pred_path_str
        recommended_route = ast.literal_eval(pred_path_str_item)
        #recommended_route = ast.literal_eval(pred_path_str)

        return jsonify({'recommended_route': recommended_route})
    
    except Exception as e:
        print("Exception in /predict_route:", e)
        traceback.print_exc()
        return {"error": str(e)}, 500

if __name__ == '__main__':
    app.run(port=5000, debug=True)
