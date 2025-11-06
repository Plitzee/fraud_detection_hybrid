import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify
import joblib
from keras.models import load_model

app = Flask(__name__)

# Load models and scaler
print("Loading models...")
autoencoder = load_model('models/autoencoder_model.keras', compile=False)
xgb_model = joblib.load('models/xgboost_model.pkl')
scaler = joblib.load('models/scaler.pkl')
threshold = joblib.load('models/threshold.pkl')

# Load feature names from combined_features.csv
df_sample = pd.read_csv('combined_features.csv', nrows=1)
if 'Customer Id' in df_sample.columns:
    df_sample = df_sample.drop('Customer Id', axis=1)
feature_names = [col for col in df_sample.columns if col != 'is_fraud']

print(f"Loaded {len(feature_names)} features")
print(f"Threshold: {threshold}")

@app.route('/')
def home():
    return render_template('index.html', features=feature_names, num_features=len(feature_names))


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data from form
        input_data = []
        for feature in feature_names:
            value = float(request.form.get(feature, 0))
            input_data.append(value)
        
        input_array = np.array(input_data).reshape(1, -1)
        
        # Scale the input
        input_scaled = scaler.transform(input_array)
        
        # Autoencoder prediction
        reconstruction = autoencoder.predict(input_scaled, verbose=0)
        mse = np.mean(np.power(input_scaled - reconstruction, 2), axis=1)[0]
        ae_prediction = 1 if mse > threshold else 0
        
        # XGBoost prediction
        xgb_prediction = xgb_model.predict(input_scaled)[0]
        xgb_proba = xgb_model.predict_proba(input_scaled)[0][1]
        
        # Hybrid prediction (OR logic)
        hybrid_prediction = 1 if (ae_prediction == 1 or xgb_prediction == 1) else 0
        
        # Prepare results
        result = {
            'hybrid_prediction': 'FRAUD' if hybrid_prediction == 1 else 'NORMAL',
            'hybrid_class': int(hybrid_prediction),
            'ae_prediction': 'FRAUD' if ae_prediction == 1 else 'NORMAL',
            'ae_score': float(mse),
            'ae_threshold': float(threshold),
            'xgb_prediction': 'FRAUD' if xgb_prediction == 1 else 'NORMAL',
            'xgb_probability': float(xgb_proba * 100),
            'confidence': 'High' if abs(xgb_proba - 0.5) > 0.3 else 'Medium' if abs(xgb_proba - 0.5) > 0.1 else 'Low'
        }
        
        return render_template('index.html', 
                             features=feature_names, 
                             num_features=len(feature_names),
                             prediction=result)
    except Exception as e:
        return f"Error: {str(e)}", 400


@app.route('/predict_api', methods=['POST'])
def predict_api():
    """API endpoint for JSON predictions"""
    try:
        data = request.get_json()
        
        # Convert input to array
        input_array = np.array([data.get(feature, 0) for feature in feature_names]).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        
        # Predictions
        reconstruction = autoencoder.predict(input_scaled, verbose=0)
        mse = np.mean(np.power(input_scaled - reconstruction, 2), axis=1)[0]
        ae_prediction = 1 if mse > threshold else 0
        
        xgb_prediction = xgb_model.predict(input_scaled)[0]
        xgb_proba = xgb_model.predict_proba(input_scaled)[0][1]
        
        hybrid_prediction = 1 if (ae_prediction == 1 or xgb_prediction == 1) else 0
        
        return jsonify({
            'success': True,
            'hybrid_prediction': int(hybrid_prediction),
            'hybrid_label': 'FRAUD' if hybrid_prediction == 1 else 'NORMAL',
            'autoencoder': {
                'prediction': int(ae_prediction),
                'mse': float(mse),
                'threshold': float(threshold)
            },
            'xgboost': {
                'prediction': int(xgb_prediction),
                'probability': float(xgb_proba)
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True)