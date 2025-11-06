import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc
from xgboost import XGBClassifier
from keras.models import Model
from keras.layers import Input, Dense
from keras.callbacks import EarlyStopping
import joblib
import time

# Load dataset
print("📊 Loading combined features dataset...")
df = pd.read_csv("combined_features.csv")

# Remove Customer Id column (not a feature)
if 'Customer Id' in df.columns:
    df = df.drop('Customer Id', axis=1)

# Features and label
X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

print(f"Dataset shape: {df.shape}")
print(f"Features: {X.shape[1]} columns")
print(f"Fraud cases: {y.sum()} ({y.mean()*100:.2f}%)")
print(f"Normal cases: {(1-y).sum()} ({(1-y).mean()*100:.2f}%)")

# Check for NaN, Inf values and handle them
print("\n🔍 Checking data quality...")
if X.isnull().any().any():
    print("⚠️ Found NaN values, filling with median...")
    X = X.fillna(X.median())

if np.isinf(X.values).any():
    print("⚠️ Found Inf values, replacing with max finite values...")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())

print("✅ Data quality check passed!")

# Scale features with robust scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Clip extreme values to prevent NaN in neural network
X_scaled = np.clip(X_scaled, -10, 10)
print(f"✅ Features scaled and clipped (range: {X_scaled.min():.2f} to {X_scaled.max():.2f})")

# -------------------- Train Autoencoder --------------------
print("\n🧠 Training Autoencoder...")

input_dim = X_scaled.shape[1]
input_layer = Input(shape=(input_dim,))
# Use smaller dimensions to prevent overfitting
encoded = Dense(32, activation='relu')(input_layer)
encoded = Dense(16, activation='relu')(encoded)
decoded = Dense(32, activation='relu')(encoded)
decoded = Dense(input_dim, activation='linear')(decoded)

autoencoder = Model(input_layer, decoded)
# Use Adam with lower learning rate to prevent NaN
from keras.optimizers import Adam
autoencoder.compile(optimizer=Adam(learning_rate=0.0001), loss='mse')

X_train_auto, _, = train_test_split(X_scaled[y == 0], test_size=0.2, random_state=42)

print(f"Training on {len(X_train_auto)} normal samples...")
autoencoder.fit(
    X_train_auto,
    X_train_auto,
    epochs=50,
    batch_size=128,
    shuffle=True,
    validation_split=0.2,
    callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)],
    verbose=1
)

# Create models directory if not exists
os.makedirs("models", exist_ok=True)

# Save autoencoder
autoencoder.save("models/autoencoder_model.keras")
print("✅ Autoencoder saved")

# -------------------- Train XGBoost --------------------
print("\nTraining XGBoost...")

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)

start_time = time.time()
xgb = XGBClassifier(
    use_label_encoder=False, 
    eval_metric='logloss',
    max_depth=6,
    learning_rate=0.1,
    n_estimators=100,
    random_state=42
)
xgb.fit(X_train, y_train)
xgb_train_time = time.time() - start_time

# Save XGBoost model
joblib.dump(xgb, "models/xgboost_model.pkl")
print("✅ XGBoost saved")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")
print("✅ Scaler saved")

# ==================== BENCHMARK EVALUATION ====================
print("\n" + "="*60)
print("📊 MODEL PERFORMANCE BENCHMARK")
print("="*60)

# Get reconstruction errors from autoencoder
print("\n🔍 Computing Autoencoder reconstruction errors...")
X_train_reconstructed = autoencoder.predict(X_train, verbose=0)
X_test_reconstructed = autoencoder.predict(X_test, verbose=0)

train_mse = np.mean(np.power(X_train - X_train_reconstructed, 2), axis=1)
test_mse = np.mean(np.power(X_test - X_test_reconstructed, 2), axis=1)

# Find optimal threshold on training data
fraud_train_mse = train_mse[y_train == 1]
normal_train_mse = train_mse[y_train == 0]
threshold = np.percentile(normal_train_mse, 95)  # 95th percentile of normal transactions

print(f"Autoencoder Threshold: {threshold:.6f}")
print(f"Normal MSE - Mean: {normal_train_mse.mean():.6f}, Std: {normal_train_mse.std():.6f}")
print(f"Fraud MSE - Mean: {fraud_train_mse.mean():.6f}, Std: {fraud_train_mse.std():.6f}")

# Autoencoder predictions
ae_train_pred = (train_mse > threshold).astype(int)
ae_test_pred = (test_mse > threshold).astype(int)

# XGBoost predictions
print("\n🤖 Getting XGBoost predictions...")
xgb_train_pred = xgb.predict(X_train)
xgb_test_pred = xgb.predict(X_test)
xgb_train_proba = xgb.predict_proba(X_train)[:, 1]
xgb_test_proba = xgb.predict_proba(X_test)[:, 1]

# Hybrid predictions (combining both models)
print("\n🔗 Combining Autoencoder + XGBoost (Hybrid Model)...")
hybrid_train_pred = ((ae_train_pred + xgb_train_pred) >= 1).astype(int)  # OR logic
hybrid_test_pred = ((ae_test_pred + xgb_test_pred) >= 1).astype(int)

# Calculate metrics for each model
def calculate_metrics(y_true, y_pred, y_proba=None):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_proba is not None:
        metrics['ROC-AUC'] = roc_auc_score(y_true, y_proba)
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
        metrics['PR-AUC'] = auc(recall_vals, precision_vals)
    
    return metrics

# Print results
print("\n" + "-"*60)
print("📈 AUTOENCODER RESULTS")
print("-"*60)
print("\nTraining Set:")
ae_train_metrics = calculate_metrics(y_train, ae_train_pred)
for metric, value in ae_train_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\nTest Set:")
ae_test_metrics = calculate_metrics(y_test, ae_test_pred)
for metric, value in ae_test_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\n" + "-"*60)
print("📈 XGBOOST RESULTS")
print("-"*60)
print("\nTraining Set:")
xgb_train_metrics = calculate_metrics(y_train, xgb_train_pred, xgb_train_proba)
for metric, value in xgb_train_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\nTest Set:")
xgb_test_metrics = calculate_metrics(y_test, xgb_test_pred, xgb_test_proba)
for metric, value in xgb_test_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\n" + "-"*60)
print("📈 HYBRID MODEL RESULTS (Autoencoder + XGBoost)")
print("-"*60)
print("\nTraining Set:")
hybrid_train_metrics = calculate_metrics(y_train, hybrid_train_pred)
for metric, value in hybrid_train_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\nTest Set:")
hybrid_test_metrics = calculate_metrics(y_test, hybrid_test_pred)
for metric, value in hybrid_test_metrics.items():
    print(f"  {metric}: {value:.4f}")

# Confusion Matrix
print("\n" + "-"*60)
print("📊 CONFUSION MATRIX (Test Set)")
print("-"*60)
print("\nHybrid Model:")
cm = confusion_matrix(y_test, hybrid_test_pred)
print(f"  True Negatives:  {cm[0,0]}")
print(f"  False Positives: {cm[0,1]}")
print(f"  False Negatives: {cm[1,0]}")
print(f"  True Positives:  {cm[1,1]}")

# Training time
print("\n" + "-"*60)
print("⏱️ TRAINING TIME")
print("-"*60)
print(f"  XGBoost Training Time: {xgb_train_time:.2f} seconds")

# Summary
print("\n" + "="*60)
print("✅ MODEL TRAINING COMPLETED")
print("="*60)
print(f"📁 Models saved in: ./models/")
print(f"   - autoencoder_model.keras")
print(f"   - xgboost_model.pkl")
print(f"   - scaler.pkl")
print(f"   - threshold: {threshold}")
print("\n💡 Recommendation: Use HYBRID MODEL for best balance of precision and recall")

# Save threshold and metrics for later use
joblib.dump(threshold, "models/threshold.pkl")
joblib.dump({
    'autoencoder': ae_test_metrics,
    'xgboost': xgb_test_metrics,
    'hybrid': hybrid_test_metrics
}, "models/metrics.pkl")

print("="*60)