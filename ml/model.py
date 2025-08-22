import joblib
import numpy as np

def load_model(path="ml/model.pkl"):
    return joblib.load(path)

def predict_route(model, features):
    features = np.array(features).reshape(1, -1)
    result = model.predict(features)[0]
    # If the route is a string, split into list (e.g., "['A', 'B']") else convert as needed
    if isinstance(result, (np.ndarray, list, tuple)):
        route = [str(x) for x in result]
    else:
        # If result is a string representation of a list, parse it
        try:
            import ast
            route = [str(x) for x in ast.literal_eval(result)]
        except:
            route = [str(result)]
    return route
