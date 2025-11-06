# 🚀 HƯỚNG DẪN CHẠY NHANH

## Bước 1: Cài đặt dependencies
```bash
pip install -r requirements.txt
```

## Bước 2: Train model và xem benchmark
```bash
python train_models.py
```

**Output sẽ hiển thị:**
- ✅ Quá trình training
- 📊 Autoencoder reconstruction errors
- 🤖 XGBoost training
- 📈 **BENCHMARK CHI TIẾT**:
  - Accuracy, Precision, Recall, F1-Score
  - ROC-AUC, PR-AUC
  - Confusion Matrix
  - So sánh 3 models: Autoencoder, XGBoost, Hybrid

## Bước 3: Xem lại benchmark (optional)
```bash
python view_benchmark.py
```

## Bước 4: Test model với sample data
```bash
python quick_test.py
```

Sẽ test model với 10 samples (5 normal, 5 fraud) và hiển thị:
- Kết quả từng sample
- So sánh 3 models
- Accuracy trên test samples

## Bước 5: Chạy web application
```bash
python app.py
```

Truy cập: http://localhost:5000

**Giao diện web cho phép:**
- Nhập features của giao dịch
- Xem kết quả từ cả 3 models
- Hiển thị chi tiết:
  - Autoencoder MSE và threshold
  - XGBoost probability
  - Hybrid final decision

---

## 📊 Hiểu kết quả Benchmark

Sau khi chạy `train_models.py`, bạn sẽ thấy:

### 1. Autoencoder Results
- **MSE (Mean Squared Error)**: Sai số reconstruction
- **Threshold**: Ngưỡng để phân biệt fraud/normal
- MSE > Threshold → FRAUD

### 2. XGBoost Results
- **Accuracy**: Tỷ lệ dự đoán đúng
- **Precision**: Trong các dự đoán FRAUD, bao nhiêu là đúng?
- **Recall**: Trong các FRAUD thực tế, bao nhiêu được phát hiện?
- **F1-Score**: Cân bằng Precision và Recall
- **ROC-AUC**: Khả năng phân biệt fraud/normal
- **PR-AUC**: Hiệu suất trên data mất cân bằng

### 3. Hybrid Model Results
- Kết hợp Autoencoder và XGBoost
- Logic: Nếu **một trong hai** model phát hiện fraud → FRAUD
- Thường có **Recall cao hơn** (bắt nhiều fraud hơn)
- Trade-off: Có thể có false positive nhiều hơn

---

## 🎯 Khuyến nghị sử dụng

### Khi nào dùng HYBRID MODEL?
✅ Cần bắt được nhiều fraud nhất có thể
✅ Bảo mật là ưu tiên hàng đầu
✅ Chấp nhận một số false alarm

### Khi nào dùng XGBOOST?
✅ Cần cân bằng giữa phát hiện fraud và giảm false alarm
✅ Muốn F1-score cao
✅ Có team review các case đáng ngờ

### Khi nào dùng AUTOENCODER?
✅ Chỉ muốn phát hiện giao dịch bất thường
✅ Cần giải thích được tại sao bất thường
✅ Kết hợp với rule-based system

---

## 🔧 Troubleshooting

**Lỗi: "Cannot find combined_features.csv"**
→ Đảm bảo file ở cùng thư mục với train_models.py

**Lỗi: "Models not found"**
→ Chạy `python train_models.py` trước

**Lỗi: Import errors**
→ `pip install -r requirements.txt`

**Memory error**
→ Giảm batch_size trong code hoặc sample data nhỏ hơn

---

## 📞 Hỗ trợ

Nếu gặp vấn đề:
1. Kiểm tra lại các bước trên
2. Đảm bảo Python version >= 3.7
3. Kiểm tra file combined_features.csv có đúng format không
4. Xem log errors chi tiết

**Chúc bạn thành công! 🎉**
