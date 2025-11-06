# 🛡️ Fraud Detection Hybrid Model

Hệ thống phát hiện gian lận sử dụng mô hình hybrid kết hợp **Autoencoder** (phát hiện anomaly) và **XGBoost** (phân loại) để đạt hiệu quả tốt nhất.

## 🎯 Tính năng

- ✅ **Autoencoder**: Phát hiện giao dịch bất thường dựa trên reconstruction error
- ✅ **XGBoost**: Phân loại giao dịch fraud/normal với độ chính xác cao
- ✅ **Hybrid Model**: Kết hợp 2 model để tăng recall (phát hiện nhiều fraud hơn)
- ✅ **Benchmark chi tiết**: Hiển thị đầy đủ metrics để đánh giá hiệu quả
- ✅ **Web Interface**: Giao diện web thân thiện để test model
- ✅ **REST API**: API endpoint để tích hợp vào hệ thống khác

## 📊 Dataset

Model được train trên `combined_features.csv` với các features:
- Customer behavior features (Late delivery, Benefit, Profit, Sales, etc.)
- Order features (Item quantity, discount, shipping time, etc.)
- Graph features (degree centrality, betweenness, closeness, community)
- Target: `is_fraud` (0 = Normal, 1 = Fraud)

## 🚀 Cài đặt

### 1. Clone hoặc download project

### 2. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 3. Đảm bảo file `combined_features.csv` ở trong thư mục gốc

## 🎓 Training Model

Chạy lệnh sau để train model:

```bash
python train_models.py
```

Output sẽ bao gồm:
- ✅ Model training progress
- 📊 Autoencoder reconstruction errors
- 🤖 XGBoost training
- 📈 **BENCHMARK CHI TIẾT** với tất cả metrics:
  - Accuracy, Precision, Recall, F1-Score
  - ROC-AUC, PR-AUC
  - Confusion Matrix
  - Training time
  - So sánh 3 models: Autoencoder, XGBoost, Hybrid

### Models được lưu trong thư mục `models/`:
- `autoencoder_model.keras` - Autoencoder model
- `xgboost_model.pkl` - XGBoost classifier
- `scaler.pkl` - StandardScaler để chuẩn hóa data
- `threshold.pkl` - Threshold cho Autoencoder
- `metrics.pkl` - Metrics của tất cả models

## 📊 Xem Benchmark

Sau khi train xong, xem lại benchmark bất cứ lúc nào:

```bash
python view_benchmark.py
```

Sẽ hiển thị:
- 📊 Bảng so sánh metrics của 3 models
- 🏆 Model tốt nhất cho từng metric
- 📈 Phân tích chi tiết hiệu suất
- 💡 Gợi ý sử dụng model phù hợp

## 🌐 Chạy Web Application

```bash
python app.py
```

Truy cập: http://localhost:5000

### Giao diện Web:
- Nhập các features của giao dịch
- Click "Phát hiện Fraud"
- Xem kết quả từ cả 3 models:
  - **Autoencoder**: MSE score và threshold
  - **XGBoost**: Xác suất fraud (%)
  - **Hybrid**: Kết luận cuối cùng

## 🔌 API Usage

### Endpoint: POST `/predict_api`

```python
import requests
import json

url = "http://localhost:5000/predict_api"

# Chuẩn bị data (tất cả features)
data = {
    "Late_delivery_risk_mean": 0.5,
    "Benefit per order_mean": 50.0,
    # ... tất cả features khác
}

response = requests.post(url, json=data)
result = response.json()

print(result)
# Output:
# {
#   "success": true,
#   "hybrid_prediction": 0,
#   "hybrid_label": "NORMAL",
#   "autoencoder": {
#     "prediction": 0,
#     "mse": 0.0123,
#     "threshold": 0.0150
#   },
#   "xgboost": {
#     "prediction": 0,
#     "probability": 0.15
#   }
# }
```

## 📈 Model Performance

### Hiểu các metrics:

| Metric | Ý nghĩa | Quan trọng khi nào? |
|--------|---------|---------------------|
| **Accuracy** | Tỷ lệ dự đoán đúng tổng thể | Dataset cân bằng |
| **Precision** | Trong các dự đoán FRAUD, bao nhiêu là đúng? | Muốn giảm false alarm |
| **Recall** | Trong các FRAUD thực tế, bao nhiêu được phát hiện? | Muốn bắt hết fraud |
| **F1-Score** | Cân bằng giữa Precision và Recall | Muốn model cân bằng |
| **ROC-AUC** | Khả năng phân biệt fraud/normal | Đánh giá tổng thể |
| **PR-AUC** | Hiệu suất trên data mất cân bằng | Dataset có ít fraud |

### Khi nào dùng model nào?

🔐 **Dùng HYBRID MODEL** khi:
- Cần bắt được nhiều fraud nhất có thể (high recall)
- Chấp nhận một số false positive
- Ưu tiên bảo mật cao

⚖️ **Dùng XGBOOST** khi:
- Cần cân bằng giữa phát hiện fraud và giảm false alarm
- Muốn F1-score cao
- Có team review các case đáng ngờ

🎯 **Dùng AUTOENCODER** khi:
- Chỉ muốn phát hiện giao dịch bất thường
- Cần giải thích được tại sao bất thường (reconstruction error)
- Kết hợp với rule-based system

## 📁 Cấu trúc Project

```
fraud_detection_hybrid-main/
├── train_models.py          # Train model và hiện benchmark
├── app.py                   # Flask web application
├── view_benchmark.py        # Xem benchmark đã train
├── combined_features.csv    # Dataset
├── requirements.txt         # Dependencies
├── README_VI.md            # File này
├── templates/
│   └── index.html          # Web interface
└── models/                 # Thư mục chứa models (tự tạo khi train)
    ├── autoencoder_model.keras
    ├── xgboost_model.pkl
    ├── scaler.pkl
    ├── threshold.pkl
    └── metrics.pkl
```

## 🔧 Tùy chỉnh Model

### Thay đổi Autoencoder architecture:

Trong `train_models.py`:
```python
# Tăng/giảm số neurons trong hidden layers
encoded = Dense(14, activation='relu')(input_layer)  # Layer 1
encoded = Dense(7, activation='relu')(encoded)        # Layer 2 (bottleneck)
```

### Thay đổi XGBoost parameters:

```python
xgb = XGBClassifier(
    max_depth=6,           # Độ sâu cây
    learning_rate=0.1,     # Tốc độ học
    n_estimators=100,      # Số cây
    # Thêm parameters khác
)
```

### Thay đổi Hybrid logic:

Hiện tại dùng **OR logic**: `(AE predicts fraud) OR (XGB predicts fraud) → FRAUD`

Có thể thay đổi thành:
- **AND logic**: Cả 2 model đều phải predict fraud
- **Weighted**: Tính điểm có trọng số
- **Threshold-based**: Dùng probability thresholds

## 🐛 Troubleshooting

### Error: "Cannot find combined_features.csv"
→ Đảm bảo file CSV ở cùng thư mục với `train_models.py`

### Error: "Models not found"
→ Chạy `python train_models.py` trước khi chạy `app.py`

### Error: Import errors
→ Cài đặt lại dependencies: `pip install -r requirements.txt`

### Memory error khi train
→ Giảm batch_size trong autoencoder hoặc sample data nhỏ hơn

## 📚 References

- **Autoencoder for Anomaly Detection**: Phát hiện giao dịch bất thường dựa trên reconstruction error
- **XGBoost**: Gradient Boosting classifier cho fraud detection
- **Hybrid Approach**: Kết hợp unsupervised (AE) và supervised (XGB) learning

## 👨‍💻 Development

Để tiếp tục phát triển:

1. **Thêm features mới**: Update code load data trong `train_models.py`
2. **Thử model khác**: LSTM, Random Forest, Neural Networks
3. **Ensemble methods**: Voting, Stacking, Blending
4. **Feature engineering**: Tạo thêm features từ data gốc
5. **Hyperparameter tuning**: GridSearch, RandomSearch, Optuna

## 📝 License

Free to use for educational and commercial purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

**Tạo bởi**: AI Assistant
**Ngày cập nhật**: 2025
**Version**: 2.0 - Hybrid Model with Comprehensive Benchmark
