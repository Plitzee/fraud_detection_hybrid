"""
Quick test script để test model với sample data từ CSV
"""
import pandas as pd
import numpy as np
import joblib
from keras.models import load_model

def test_model():
    print("🧪 Testing Fraud Detection Models\n")
    print("="*60)
    
    # Load models
    print("📦 Loading models...")
    try:
        autoencoder = load_model('models/autoencoder_model.keras', compile=False)
        xgb_model = joblib.load('models/xgboost_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        threshold = joblib.load('models/threshold.pkl')
        print("✅ Models loaded successfully!\n")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        print("Please run train_models.py first!\n")
        return
    
    # Load sample data
    print("📊 Loading test data...")
    df = pd.read_csv('combined_features.csv')
    
    if 'Customer Id' in df.columns:
        df = df.drop('Customer Id', axis=1)
    
    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']
    
    # Take 10 samples: 5 normal, 5 fraud
    normal_samples = df[df['is_fraud'] == 0].head(5)
    fraud_samples = df[df['is_fraud'] == 1].head(5)
    
    test_samples = pd.concat([normal_samples, fraud_samples])
    X_test = test_samples.drop('is_fraud', axis=1)
    y_test = test_samples['is_fraud']
    
    print(f"✅ Loaded {len(test_samples)} test samples (5 normal, 5 fraud)\n")
    
    # Scale data
    X_scaled = scaler.transform(X_test)
    
    # Make predictions
    print("🔮 Making predictions...\n")
    print("="*60)
    
    for idx, (i, row) in enumerate(test_samples.iterrows()):
        x_scaled = X_scaled[idx:idx+1]
        true_label = y_test.iloc[idx]
        
        # Autoencoder
        reconstruction = autoencoder.predict(x_scaled, verbose=0)
        mse = np.mean(np.power(x_scaled - reconstruction, 2))
        ae_pred = 1 if mse > threshold else 0
        
        # XGBoost
        xgb_pred = xgb_model.predict(x_scaled)[0]
        xgb_proba = xgb_model.predict_proba(x_scaled)[0][1]
        
        # Hybrid
        hybrid_pred = 1 if (ae_pred == 1 or xgb_pred == 1) else 0
        
        # Print results
        print(f"\n📋 Sample #{idx + 1}")
        print(f"   True Label: {'FRAUD' if true_label == 1 else 'NORMAL'}")
        print(f"   ├─ Autoencoder: {'FRAUD' if ae_pred == 1 else 'NORMAL'} (MSE: {mse:.6f})")
        print(f"   ├─ XGBoost: {'FRAUD' if xgb_pred == 1 else 'NORMAL'} (Prob: {xgb_proba*100:.2f}%)")
        print(f"   └─ Hybrid: {'FRAUD' if hybrid_pred == 1 else 'NORMAL'}")
        
        # Check if correct
        ae_correct = "✅" if ae_pred == true_label else "❌"
        xgb_correct = "✅" if xgb_pred == true_label else "❌"
        hybrid_correct = "✅" if hybrid_pred == true_label else "❌"
        
        print(f"   Results: AE {ae_correct} | XGB {xgb_correct} | Hybrid {hybrid_correct}")
        print("-"*60)
    
    # Calculate accuracy on these samples
    X_scaled_all = scaler.transform(X_test)
    
    # Autoencoder predictions
    reconstructions = autoencoder.predict(X_scaled_all, verbose=0)
    mse_all = np.mean(np.power(X_scaled_all - reconstructions, 2), axis=1)
    ae_preds = (mse_all > threshold).astype(int)
    
    # XGBoost predictions
    xgb_preds = xgb_model.predict(X_scaled_all)
    
    # Hybrid predictions
    hybrid_preds = ((ae_preds + xgb_preds) >= 1).astype(int)
    
    # Calculate accuracy
    ae_acc = (ae_preds == y_test).sum() / len(y_test)
    xgb_acc = (xgb_preds == y_test).sum() / len(y_test)
    hybrid_acc = (hybrid_preds == y_test).sum() / len(y_test)
    
    print("\n" + "="*60)
    print("📊 ACCURACY ON TEST SAMPLES")
    print("="*60)
    print(f"   Autoencoder: {ae_acc*100:.2f}%")
    print(f"   XGBoost:     {xgb_acc*100:.2f}%")
    print(f"   Hybrid:      {hybrid_acc*100:.2f}%")
    print("="*60)
    
    print("\n✅ Test completed!")
    print("💡 Run 'python view_benchmark.py' to see full evaluation metrics\n")

if __name__ == "__main__":
    test_model()
