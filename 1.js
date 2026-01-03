class HeartDiseasePredictionApp:
    def predict(self):
        # Load patient data from the input form
        features = self.get_input_values()

        # Scale features using pre-trained StandardScaler
        features_scaled = self.scaler.transform([features])

        # Predict heart disease using all trained models
        for name, model in self.all_models.items():
            prediction = model.predict(features_scaled)
            probability = model.predict_proba(features_scaled)
