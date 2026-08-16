# Prediction script for API
import pickle
import pandas as pd
import numpy as np
import json

class ModelPredictor:
    def __init__(self, model_dir="."):
        # Load model and artifacts
        with open(f"{model_dir}/model.pkl", "rb") as f:
            self.model = pickle.load(f)
        with open(f"{model_dir}/scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)
        with open(f"{model_dir}/feature_names.pkl", "rb") as f:
            self.feature_names = pickle.load(f)

        # Load metadata if available
        try:
            with open(f"{model_dir}/metadata.json", "r") as f:
                self.metadata = json.load(f)
        except:
            self.metadata = {}

    def predict(self, data):
        """
        Make predictions on new data.

        Parameters:
        data: dict or DataFrame with feature values

        Returns:
        dict: predictions, probabilities, and classes
        """
        # Convert to DataFrame if dict
        if isinstance(data, dict):
            # Ensure all features are present
            for feature in self.feature_names:
                if feature not in data:
                    data[feature] = 0  # Default value
            df = pd.DataFrame([data])
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            raise ValueError("Data must be dict or pandas DataFrame")

        # Ensure correct columns and order
        df = df[self.feature_names]

        # Scale
        X_scaled = self.scaler.transform(df)

        # Predict
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)

        return {
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist(),
            "classes": self.model.classes_.tolist(),
            "features_used": self.feature_names
        }

    def predict_single(self, **kwargs):
        """Make prediction on single sample using keyword arguments."""
        return self.predict(kwargs)

# Example usage
if __name__ == "__main__":
    # Initialize predictor
    predictor = ModelPredictor()

    # Create sample data (all zeros)
    sample_data = {feature: 0 for feature in predictor.feature_names}

    # Make prediction
    result = predictor.predict(sample_data)

    print("="*60)
    print("API PREDICTION TEST")
    print("="*60)
    print(f"Features expected: {len(predictor.feature_names)}")
    print(f"Prediction: {result["predictions"][0]}")
    print(f"Probabilities: {result["probabilities"][0]}")
    print(f"Classes: {result["classes"]}")
    print("="*60)
