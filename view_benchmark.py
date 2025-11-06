"""
Script để xem benchmark của model đã train
"""
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate

def view_benchmark():
    try:
        # Load metrics
        metrics = joblib.load("models/metrics.pkl")
        threshold = joblib.load("models/threshold.pkl")
        
        print("\n" + "="*80)
        print(" "*20 + "🎯 FRAUD DETECTION HYBRID MODEL BENCHMARK")
        print("="*80)
        
        # Model comparison table
        print("\n📊 MODEL COMPARISON (Test Set)")
        print("-"*80)
        
        comparison_data = []
        for model_name, model_metrics in metrics.items():
            row = [model_name.upper()]
            for metric_name, value in model_metrics.items():
                row.append(f"{value:.4f}")
            comparison_data.append(row)
        
        headers = ["Model"] + list(metrics['autoencoder'].keys())
        print(tabulate(comparison_data, headers=headers, tablefmt="grid"))
        
        # Best model recommendation
        print("\n" + "="*80)
        print("🏆 MODEL RECOMMENDATIONS")
        print("-"*80)
        
        # Find best F1 score
        best_f1_model = max(metrics.items(), key=lambda x: x[1]['F1-Score'])
        print(f"✅ Best F1-Score: {best_f1_model[0].upper()} ({best_f1_model[1]['F1-Score']:.4f})")
        
        # Find best recall
        best_recall_model = max(metrics.items(), key=lambda x: x[1]['Recall'])
        print(f"✅ Best Recall: {best_recall_model[0].upper()} ({best_recall_model[1]['Recall']:.4f})")
        
        # Find best precision
        best_precision_model = max(metrics.items(), key=lambda x: x[1]['Precision'])
        print(f"✅ Best Precision: {best_precision_model[0].upper()} ({best_precision_model[1]['Precision']:.4f})")
        
        if 'xgboost' in metrics and 'ROC-AUC' in metrics['xgboost']:
            print(f"✅ XGBoost ROC-AUC: {metrics['xgboost']['ROC-AUC']:.4f}")
            print(f"✅ XGBoost PR-AUC: {metrics['xgboost']['PR-AUC']:.4f}")
        
        # Analysis
        print("\n" + "="*80)
        print("📈 ANALYSIS & INSIGHTS")
        print("-"*80)
        
        ae_metrics = metrics['autoencoder']
        xgb_metrics = metrics['xgboost']
        hybrid_metrics = metrics['hybrid']
        
        print("\n🧠 Autoencoder Performance:")
        print(f"   - Good at detecting anomalies (Recall: {ae_metrics['Recall']:.4f})")
        print(f"   - Threshold: {threshold:.6f}")
        print(f"   - May have false positives (Precision: {ae_metrics['Precision']:.4f})")
        
        print("\n🤖 XGBoost Performance:")
        print(f"   - Balanced classifier (F1-Score: {xgb_metrics['F1-Score']:.4f})")
        print(f"   - Precision: {xgb_metrics['Precision']:.4f} | Recall: {xgb_metrics['Recall']:.4f}")
        if 'ROC-AUC' in xgb_metrics:
            print(f"   - ROC-AUC: {xgb_metrics['ROC-AUC']:.4f} (discrimination ability)")
        
        print("\n🔗 Hybrid Model Performance:")
        print(f"   - Combined approach using OR logic")
        print(f"   - F1-Score: {hybrid_metrics['F1-Score']:.4f}")
        print(f"   - Recall: {hybrid_metrics['Recall']:.4f} (catch more frauds)")
        print(f"   - Precision: {hybrid_metrics['Precision']:.4f} (some false alarms)")
        
        # Recommendations
        print("\n" + "="*80)
        print("💡 USAGE RECOMMENDATIONS")
        print("-"*80)
        print("\n1. For High Security (catch all frauds):")
        print("   → Use HYBRID MODEL (higher recall, acceptable false positives)")
        
        print("\n2. For Balanced Approach:")
        print("   → Use XGBOOST (best F1-score, balanced precision/recall)")
        
        print("\n3. For Low False Alarm:")
        print("   → Use XGBOOST with higher threshold (better precision)")
        
        # Confusion Matrix insights
        print("\n" + "="*80)
        print("📊 UNDERSTANDING THE METRICS")
        print("-"*80)
        print("""
Accuracy:  Overall correctness of predictions
Precision: Of all predicted frauds, how many are actually frauds?
           (Important to minimize false alarms)
Recall:    Of all actual frauds, how many did we catch?
           (Important to catch all fraudulent transactions)
F1-Score:  Harmonic mean of Precision and Recall
           (Balance between catching frauds and minimizing false alarms)
ROC-AUC:   Ability to distinguish between fraud and normal
           (Higher is better, 0.5 = random, 1.0 = perfect)
PR-AUC:    Performance on imbalanced data
           (More relevant for fraud detection with few fraud cases)
        """)
        
        print("="*80)
        print("✅ Benchmark loaded successfully!")
        print("="*80 + "\n")
        
    except FileNotFoundError:
        print("❌ Error: Metrics file not found!")
        print("Please run train_models.py first to train the model and generate metrics.")
    except Exception as e:
        print(f"❌ Error loading benchmark: {e}")

if __name__ == "__main__":
    view_benchmark()
