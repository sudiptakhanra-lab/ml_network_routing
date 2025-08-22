from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
from network.simulator import load_topology, generate_training_data

def train_model(X, y, save_path="ml/model.pkl", le_path="ml/label_encoder.pkl"):
    # Encode path labels (which are lists) as strings for classification
    y_strings = [str(label) for label in y]
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_strings)
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    print(f"Train accuracy: {model.score(X_train, y_train):.3f}")
    print(f"Test accuracy: {model.score(X_test, y_test):.3f}")
    joblib.dump(model, save_path)
    joblib.dump(label_encoder, le_path)  # Save label encoder for API use
    return model, label_encoder

if __name__ == "__main__":
    # Example: train on sample_network.csv with 10 samples per src-dst pair
    G = load_topology("data/sample_network.csv")
    X, y = generate_training_data(G, n_samples_per_pair=10)
    model, le = train_model(X, y)
    print("Training completed successfully.")