# THIẾT KẾ GIẢI PHÁP DỰ ÁN — BÀI THỰC HÀNH 4 (NHÓM 3)

*(Tài liệu này trình bày cách giải quyết bài toán theo 6 câu hỏi: Làm gì, Tại sao, Dùng gì, Khi nào, Ở đâu và Làm như thế nào — không lặp lại phần mô tả đề bài trong `project_description.md`.)*

---

## 1. WHAT — Cần làm những việc gì với bộ dữ liệu này?

Khi nhận tệp dữ liệu nhà ở Boston thô (`506` dòng, `14` cột viết tắt), nhóm chia quy trình xử lý thành 5 việc chính theo đúng trình tự:

1. **Khám phá dữ liệu ban đầu:** Chỉ đọc tệp gốc để giải nghĩa 14 cột, kiểm tra ô trống/trùng lặp, xem phân phối giá nhà `MEDV`, phát hiện cụm 16 khu vực bị chặn trần `50.0` và đo tương quan giữa các cột để phát hiện đa cộng tuyến.
2. **Làm sạch, đổi tên và chuẩn bị đầu vào:** Lọc 16 mẫu chạm trần `MEDV = 50.0`, loại cột đa cộng tuyến `RAD`, đổi tên 12 đặc trưng + biến mục tiêu sang tiếng Anh dễ hiểu kèm bảng chú thích tiếng Việt, chia độc lập 80% Train / 20% Test và chuẩn hóa `StandardScaler` chỉ học trên Train.
3. **Huấn luyện và tối ưu 4 mô hình:** Cài đặt mạng nơ-ron MLP bằng **PyTorch** và 3 thuật toán hồi quy tự viết bằng NumPy trong `models/algorithms/`, chạy kiểm định chéo 5-Fold CV đủ 5 độ đo (khớp `StandardScaler` trong từng fold), dò bộ siêu tham số tối ưu qua `GridSearchCV` và theo dõi đường cong học tập MLP bằng trung bình 5-Fold CV trên tập Train.
4. **Đánh giá độc lập trên tập Test:** Chấm đủ 5 độ đo (`R²`, `RMSE`, `MAE`, `MSE`, `MAPE`) và đo tốc độ suy luận trên 98 khu vực kiểm thử chưa từng chạm tới, vẽ biểu đồ đối soát/phần dư, bóc tách mức độ quan trọng 12 đặc trưng và tự động đóng gói mô hình dẫn đầu.
5. **Chạy thử dự báo tương tác:** Nạp trực tiếp tệp trọng số `mlp_house_price.pt`, 3 tệp `.joblib` và `preprocessor.joblib` trong `notebooks/demo.ipynb` để dự báo giá nhà thực tế và kịch bản tự nhập.

---

## 2. WHY — Tại sao phải làm từng bước đó?

- **Tại sao chuyển mạng MLP từ Keras sang PyTorch?**
  Theo yêu cầu của giảng viên, dùng **PyTorch** (`torch.nn.Sequential`, `nn.Linear`, `nn.ReLU`, `Adam`, `MSELoss`) giúp kiểm soát minh bạch toàn bộ vòng lặp lan truyền tiến, tính mất mát, lan truyền ngược (`loss.backward()`) và cập nhật trọng số (`optimizer.step()`), đồng thời dễ bọc thành lớp chuẩn `BaseEstimator` để chạy đồng nhất với `Pipeline` và `GridSearchCV`.
- **Tại sao lọc 16 mẫu chạm trần `MEDV = 50.0` và bỏ cột `RAD`?**
  - Bộ khảo sát 1978 cắt cụt mọi khu nhà từ `$50,000` trở lên về đúng `50.0`, khiến 16 mẫu ở biên phải mang giá trị giả tạo gây méo sai số phần dư. Lọc bỏ còn **490 mẫu** giúp đường hồi quy bám đúng thực tế hơn và giảm mạnh phương sai giữa các fold CV.
  - Hai cột `RAD` và `TAX` có tương quan tới **`+0.9102`** (trùng lặp thông tin rất cao), trong khi `TAX` gắn với giá nhà chặt hơn (`-0.5724` so với `-0.4763` trên 490 mẫu) → bỏ `RAD`, giữ `TAX`.
- **Tại sao đổi tên cột sang tiếng Anh kèm bảng chú thích tiếng Việt?**
  Tên cột gốc (`CRIM`, `ZN`, `INDUS`, `LSTAT`, `PTRATIO`, `MEDV`...) đều viết tắt khó nhớ; đổi sang tên tiếng Anh tự giải nghĩa từ Chặng 2 trở đi và đặt bảng chú thích tiếng Việt ngay trong Báo cáo 02 giúp trình bày liền mạch, dễ hiểu.
- **Tại sao chuẩn hóa `StandardScaler` và vẽ Learning Curve bằng trung bình 5-Fold CV?**
  - Thang đo gốc chênh nhau hàng trăm lần (`property_tax_rate` từ `187–711`, `air_pollution_nox` chỉ `0.385–0.871`), nên chuẩn hóa Z-score bắt buộc phải có để bộ tối ưu `Adam` của mạng MLP hội tụ nhanh.
  - Tính Learning Curve bằng trung bình 5-Fold CV trên `392` mẫu Train và fit mới `StandardScaler` bên trong từng fold giúp tập Test (`98` mẫu) giữ nguyên tính độc lập 100% (chống Data Leakage triệt để), đồng thời khớp chính xác với số liệu 5-Fold CV ở Mục 3.

---

## 3. WHICH — Dùng công cụ, thuật toán và độ đo nào?

| Thành phần | Lựa chọn trong dự án | Lý do lựa chọn |
| :--- | :--- | :--- |
| **Ngôn ngữ & thư viện** | Python 3.10 (`Mikoto`), **PyTorch (`torch 2.14.1`)**, NumPy, Pandas, Scikit-learn, Matplotlib, Joblib | Đáp ứng yêu cầu dùng PyTorch cho mạng nơ-ron, kết hợp hệ sinh thái chuẩn để xử lý bảng và vẽ biểu đồ. |
| **4 thuật toán trong `models/algorithms/`** | 1. MLP PyTorch (`multilayer_perceptron.py`)<br>2. Hồi quy tuyến tính (`linear_regression.py`)<br>3. Cây quyết định (`decision_tree.py`)<br>4. Rừng ngẫu nhiên (`random_forest.py`) | Đặt chung 1 gói thuật toán gọn gàng, đều kế thừa `BaseEstimator, RegressorMixin` để chạy chung `Pipeline` và `GridSearchCV`. |
| **5 độ đo đánh giá (`$1,000 USD`)** | **$R^2$** (tỷ lệ giải thích phương sai, càng gần 1 càng tốt)<br>**RMSE** (sai số chuẩn, phạt nặng lệch lớn)<br>**MAE** (sai số tuyệt đối trung bình dễ hình dung)<br>**MSE** (hàm mất mát bình phương)<br>**MAPE (%)** (tỷ lệ sai lệch phần trăm) | Đánh giá đồng nhất cả bước 5-Fold CV (Chặng 3) lẫn bước kiểm tra tập Test (Chặng 4). |
| **Tiêu chí chọn mô hình tốt nhất** | Tự động chọn mô hình có **$R^2$ cao nhất trên tập Test** (ưu tiên **RMSE thấp hơn** nếu hòa) | Khách quan hoàn toàn, không gán cứng bằng tay trong code. |

---

## 4. WHEN — Các giai đoạn thực hiện

Dự án gồm **5 giai đoạn nối tiếp** (4 chặng tự động qua `scripts/run_pipeline.py` + 1 bước chạy thử tương tác):
1. **Chặng 1 — Khám phá dữ liệu (EDA):** Chỉ đọc tệp thô, xuất 4 biểu đồ `eda_01..04.png` và `01_data_report.html`.
2. **Chặng 2 — Làm sạch, đổi tên & chuẩn hóa:** Lọc 16 mẫu `MEDV = 50.0`, bỏ `RAD`, đổi tên 12 cột + mục tiêu, chia 80/20 và khớp `StandardScaler` trên Train.
3. **Chặng 3 — Huấn luyện & tìm siêu tham số:** Chạy 5-Fold CV mặc định (5 độ đo), `GridSearchCV` cho cả 4 mô hình, chấm lại 5-Fold CV sau tối ưu, vẽ Learning Curve MLP từ validation nội bộ và fit 100% Train.
4. **Chặng 4 — Đánh giá độc lập tập Test:** Chấm 5 độ đo + đo `Latency` trên 98 mẫu Test, vẽ 3 biểu đồ `model_02..04.png`, đóng gói `metadata.json` và `best_model.joblib`.
5. **Bước 5 — Chạy thử tương tác:** Chạy `notebooks/demo.ipynb` dự báo mẫu thật và kịch bản tự nhập trên cả 4 mô hình.

---

## 5. WHERE — Cây thư mục thực tế của dự án

```text
PRACTICE 4_PREDICTING_HOUSE_PRICES/
├── data/
│   ├── raw/                  # Dữ liệu gốc boston_housing.csv (506 dòng × 14 cột, chỉ đọc)
│   ├── processed/            # Dữ liệu sạch (490 × 13), tập train/test, train_test_data.joblib và mảng .npy
│   └── scripts/              # Module EDA và làm sạch dữ liệu dùng chung
├── docs/
│   ├── description/          # Mô tả dự án, thiết kế giải pháp và lý thuyết 4 thuật toán
│   ├── images/               # 8 biểu đồ PNG chuẩn (eda_01..04 và model_01..04)
│   └── report/               # 6 trang báo cáo HTML tự chứa (nhúng ảnh Base64)
├── logs/                     # Nhật ký thực thi chi tiết từng chặng và pipeline tổng
├── models/
│   ├── algorithms/           # 4 tệp thuật toán (multilayer_perceptron.py + 3 tệp Scratch NumPy)
│   └── saved_models/         # mlp_house_price.pt, 4 tệp .joblib, preprocessor.joblib và metadata.json
├── notebooks/                # 4 sổ tay .ipynb (EDA → FE → Train/Eval → Demo)
├── outputs/                  # 4 tệp stage_01..04.json và evaluations/benchmark_comparison.csv
├── scripts/                  # 11 kịch bản điều phối, huấn luyện, đánh giá, dựng báo cáo và run_pipeline
├── .gitignore                # Loại trừ tệp tạm, mô hình nặng (.joblib, .pt, .h5) và mảng .npy
└── requirements.txt          # Danh sách thư viện Python (PyTorch, NumPy, Pandas, Scikit-learn...)
```

**Đường đi Đầu vào ➔ Mô hình ➔ Đầu ra nằm ở đâu?**
- Xem bảng dữ liệu đã làm sạch và đổi tên: `data/processed/train.csv` và `test.csv` (12 đặc trưng tiếng Anh + `house_price_k_usd`).
- Xem định nghĩa mạng PyTorch và 3 thuật toán Scratch (`fit`, `predict`): 4 tệp trong `models/algorithms/`.
- Xem dự báo thực tế cho căn nhà mới: `notebooks/demo.ipynb` (nạp `preprocessor.joblib`, `mlp_house_price.pt` và 3 tệp `.joblib`).

---

## 6. HOW — Chi tiết triển khai 5 bước (Đầu vào ➔ Xử lý ➔ Đầu ra)

### Bước 1: Khám phá dữ liệu (`scripts/run_01_eda.py`)
- **Đầu vào:** `data/raw/boston_housing.csv` (`506` khu vực, `14` cột).
- **Xử lý:** Lập bảng kiểm tra 14 cột kèm nghĩa tiếng Việt; tính thống kê mô tả và ngoại lai IQR (`MEDV` trung bình `$22.53k`, trung vị `$21.20k`, `16` khu chạm trần `50.0`); lọc 2 đặc trưng tương quan mạnh đạt mốc `|r| >= 0.65` (`LSTAT = -0.7377`, `RM = +0.6954`) và phát hiện 7 cặp đa cộng tuyến mạnh đứng đầu là `RAD–TAX (+0.9102)`.
- **Đầu ra:** 4 ảnh `eda_01..04.png`, `outputs/stage_01.json` và `docs/report/01_data_report.html`.

### Bước 2: Làm sạch, đổi tên & chuẩn hóa (`scripts/run_02_fe.py`)
- **Đầu vào:** `data/raw/boston_housing.csv`.
- **Xử lý:** Lọc `16` mẫu `MEDV >= 50.0` (còn **`490` mẫu**), bỏ cột `RAD`, đổi tên 12 đặc trưng + biến mục tiêu (`house_price_k_usd`), tách độc lập `392` Train (80%) / `98` Test (20%) (`overlap = 0`) và chỉ khớp `StandardScaler` trên Train.
- **Đầu ra:** `clean_boston_housing.csv`, `train.csv`, `test.csv`, `train_test_data.joblib`, `preprocessor.joblib`, `outputs/stage_02.json` và `02_feature_pipeline_report.html`.

### Bước 3: Huấn luyện & tìm siêu tham số (`scripts/run_03_train.py`)
- **Đầu vào:** `train_test_data.joblib` (chỉ nạp `392` mẫu Train, tuyệt đối không nạp Test).
- **Xử lý:** Chạy 5-Fold CV mặc định (5 độ đo, `StandardScaler` fit trong từng fold), chạy `GridSearchCV` 78 tổ hợp cho cả 4 mô hình, chấm lại 5-Fold CV sau tối ưu, vẽ Learning Curve MLP trung bình 5-Fold CV trên `392` mẫu Train (Epoch `200`: `Val MSE = 8.9563`, `Val MAE = 2.1109` khớp tuyệt đối Mục 3) rồi fit chính thức 100% Train:
  - **MLP PyTorch:** `CV R² 0.8093 → 0.8629` (`hidden_layers=(64, 32), learning_rate=0.003, batch_size=32, epochs=200, weight_decay=0.1`, `2,945` tham số).
  - **Random Forest Scratch:** `CV R² 0.8322 → 0.8605` (`n_estimators=50, max_depth=8, max_features=0.7, min_samples_leaf=2`).
  - **Decision Tree Scratch:** `CV R² 0.7619 → 0.7619` (`max_depth=5, min_samples_split=5, min_samples_leaf=5`).
  - **Linear Regression Scratch:** `CV R² 0.7458 → 0.7478` (`l2=10.0`).
- **Đầu ra:** `mlp_house_price.pt`, 3 tệp `.joblib`, `model_01_mlp_learning_curve.png`, `outputs/stage_03.json` và `03_model_training_report.html`.

### Bước 4: Đánh giá độc lập trên tập Test (`scripts/run_04_eval.py`)
- **Đầu vào:** 4 mô hình đã lưu và `98` mẫu Test độc lập.
- **Xử lý:** Dự đoán trên Test, tính đủ 5 độ đo, đo tốc độ bằng `time.perf_counter()`, bóc tách Top 12 đặc trưng quan trọng (`low_income_pct` `39.04%`, `avg_rooms` `37.39%`, `crime_rate` `5.27%`) và chọn tự động mô hình tốt nhất:
  - **Random Forest (Tốt nhất):** $R^2 = 0.8731$ | RMSE = `2.5457` | MAE = `1.8916` | MSE = `6.4808` | MAPE = `11.22%` | Tốc độ: `0.1196 ms/mẫu`.
  - **MLP PyTorch:** $R^2 = 0.8551$ | RMSE = `2.7206` | MAE = `1.8270` | MSE = `7.4016` | MAPE = `10.84%` | Tốc độ: `0.0046 ms/mẫu`.
  - **Decision Tree:** $R^2 = 0.8445$ | RMSE = `2.8187` | MAE = `2.2255` | MSE = `7.9451` | MAPE = `12.91%`.
  - **Linear Regression:** $R^2 = 0.7460$ | RMSE = `3.6025` | MAE = `2.8135` | MSE = `12.9782` | MAPE = `16.64%`.
- **Đầu ra:** `best_model.joblib`, `metadata.json`, `benchmark_comparison.csv`, 3 ảnh `model_02..04.png`, `outputs/stage_04.json` và `04_model_evaluation_report.html`.

### Bước 5: Chạy thử dự báo tương tác (`notebooks/demo.ipynb`)
- **Đầu vào:** Thông tin 12 đặc trưng của một khu vực nhà ở (từ `test.csv` hoặc tự nhập kịch bản What-If).
- **Xử lý:** Biến đổi qua `preprocessor.joblib` (`StandardScaler`) rồi suy luận đồng thời bằng `mlp_house_price.pt` và 3 tệp `.joblib`.
- **Đầu ra:** Bảng đối chiếu giá nhà dự đoán (`$1,000 USD`) của cả 4 mô hình.
