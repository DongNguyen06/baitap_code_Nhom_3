# THIẾT KẾ DỰ ÁN — PRACTICE 4: MULTILAYER PERCEPTRON REGRESSION
## BÀI THỰC HÀNH HỌC MÁY (MACHINE LEARNING LAB) — NHÓM 3 (UTH)

---

### 1. WHAT — LÀM CÁI GÌ?
* **Bài toán:** Hồi quy dự đoán giá trị nhà ở trung vị tại Boston (`MEDV` — đơn vị: \$1,000 USD) dựa trên 13 thuộc tính cấu trúc, môi trường và kinh tế - xã hội.
* **Đầu vào / Đầu ra:**
  * *Đầu vào:* 13 vector đặc trưng số (`CRIM`, `ZN`, `INDUS`, `CHAS`, `NOX`, `RM`, `AGE`, `DIS`, `RAD`, `TAX`, `PTRATIO`, `B`, `LSTAT`).
  * *Đầu ra:* Giá trị dự đoán liên tục $\hat{y}$ (MEDV).
* **Dữ liệu thực nghiệm (`data/raw/boston_housing.csv`):**
  * Quy mô: 506 dòng, 14 cột (13 đặc trưng + 1 cột nhãn mục tiêu).
  * Chất lượng: Hoàn toàn sạch, 0 giá trị thiếu (NaN), 0 bản ghi trùng lặp.
* **Phạm vi đồ án:**
  * *Có làm:* Khám phá dữ liệu EDA (xuất 4 biểu đồ `eda_01..04`), phân tích ma trận tương quan Pearson, tiền xử lý và chia tách tập Train/Test 80/20 chống rò rỉ dữ liệu, xây dựng mạng nơ-ron đa tầng MLP (Keras) tối ưu hóa qua 100 Epochs, tự cài đặt và đóng gói 3 thuật toán hồi quy Scratch trong `models/algorithms/` (`LinearRegressionScratch`, `DecisionTreeRegressorScratch`, `RandomForestRegressorScratch`), kiểm định chéo 5-Fold CV, đo lường 5 độ đo tiêu chuẩn ($R^2$, MSE, RMSE, MAE, MAPE), xuất 4 biểu đồ mô hình `model_01..04`, biên dịch bộ 6 trang báo cáo HTML trong `docs/report/`, xuất 5 tệp logs độc lập và 4 Jupyter Notebooks (gồm `demo.ipynb`).
  * *Không làm:* Không sử dụng các kiến trúc CNN hay RNN không phù hợp với dữ liệu dạng bảng (Tabular data).
* **Kết quả mong đợi:** Mô hình MLP Keras và Random Forest Scratch giải thích $> 81\%$ biến thiên của giá nhà ($R^2 \approx 0.81 - 0.85$), sai số phần trăm tuyệt đối $\text{MAPE} \approx 11.8\% - 12.2\%$, và vượt qua 100% các bước kiểm thử tự động.

---

### 2. WHY — TẠI SAO LÀM & TẠI SAO CHỌN NHƯ VẬY?
* **Vì sao áp dụng Mạng Nơ-ron Đa tầng (MLP) cho bài toán giá nhà:** Giá bất động sản chịu ảnh hưởng phi tuyến tính mạnh mẽ (ví dụ: số phòng `RM` tăng làm giá tăng nhanh theo hàm mũ, trong khi tỷ lệ cư dân thu nhập thấp `LSTAT` kéo tụt giá nhà). Mạng nơ-ron đa tầng với các hàm kích hoạt ReLU tại các lớp ẩn có khả năng xấp xỉ hàm vạn năng (*Universal Approximation Theorem*), nắm bắt hoàn hảo các tương tác phi tuyến này.
* **Vì sao cần chuẩn hóa `StandardScaler`:** Các đặc trưng trong Boston Housing có biên độ dao động rất chênh lệch (ví dụ `TAX` lên đến 711, trong khi `NOX` chỉ từ 0.38 đến 0.87). Chuẩn hóa Z-score giúp bề mặt hàm mất mát cân đối, thuật toán Adam hội tụ nhanh và ổn định.
* **Vì sao tự cài đặt 3 mô hình Scratch trong `models/algorithms/`:**
  1. *Linear Regression Scratch (Normal Equation):* Kiểm chứng cận dưới của mô hình tuyến tính cơ sở ($R^2 = 0.6688$).
  2. *Decision Tree Regressor Scratch (Variance Reduction):* Kiểm tra năng lực phân đoạn phi tuyến dạng bậc thang ($R^2 = 0.7766$).
  3. *Random Forest Regressor Scratch (Bagging & Random Subspace):* Kiểm tra sức mạnh của phương pháp Ensemble kết hợp đa cây trên dữ liệu bảng ($R^2 = 0.8149$).

---

### 3. WHICH / WHEN / WHERE — DÙNG CÁI NÀO, KHI NÀO, Ở ĐÂU?

#### WHICH — Công cụ, thuật toán và tiêu chí đánh giá
| Thành phần | Lựa chọn kỹ thuật trong dự án | Lý do lựa chọn |
| :--- | :--- | :--- |
| **Thư viện Deep Learning** | `tensorflow.keras` (Sequential, Dense) | Thư viện chuẩn mực theo đặc tả đề bài của giảng viên, hỗ trợ theo dõi loss/val_loss qua từng Epoch. |
| **Thư viện Dữ liệu & Toán** | `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib` | Hệ sinh thái xử lý số học, đại số ma trận và trực quan hóa tiêu chuẩn công nghiệp. |
| **Kiến trúc mạng MLP** | `Input(13) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, Linear)` | Cân bằng hoàn hảo giữa năng lực biểu diễn (993 tham số) và khả năng tổng quát hóa trên 506 mẫu. |
| **3 Thuật toán Scratch** | `LinearRegressionScratch`, `DecisionTreeRegressorScratch`, `RandomForestRegressorScratch` | Tự cài đặt 100% bằng NumPy thuần túy trong `models/algorithms/`, kế thừa `BaseEstimator, RegressorMixin`. |
| **Hệ thống 5 độ đo** | $R^2$, MSE, RMSE, MAE, MAPE (%) | Đánh giá toàn diện cả phương sai giải thích ($R^2$), mất mát mô hình (MSE/RMSE) và ý nghĩa kinh tế thực tế (MAE/MAPE). |

#### WHEN — Dòng chảy 4 Chặng thực thi tuần tự
```mermaid
flowchart LR
    S1["Chặng 1: run_01_eda.py<br/>(EDA & 4 ảnh eda_01..04)"] --> S2["Chặng 2: run_02_fe.py<br/>(StandardScaler & Split 80/20)"]
    S2 --> S3["Chặng 3: run_03_train.py<br/>(MLP 100 Epochs & 3 Scratch CV)"]
    S3 --> S4["Chặng 4: run_04_eval.py<br/>(5 Độ đo & 3 ảnh model_02..04)"]
    S4 --> REP["Báo cáo: report_builder.py<br/>(6 trang HTML trong docs/report/)"]
```

#### WHERE — Cây thư mục tổ chức chuẩn công nghiệp (Đồng bộ 100% với Practice 1, 2, 3)
```text
PRACTICE 4_PREDICTING_HOUSE_PRICES/
├── data/
│   ├── raw/
│   │   └── boston_housing.csv             # Dữ liệu gốc 506 dòng x 14 cột
│   ├── processed/                         # clean_boston_housing.csv, train.csv, test.csv, train_test_data.joblib, *.npy
│   └── scripts/                           # Module xử lý dữ liệu & EDA
│       ├── __init__.py
│       ├── data_preprocessing.py          # Làm sạch và kiểm tra chất lượng dữ liệu
│       └── eda.py                         # Thống kê mô tả, IQR và vẽ 4 biểu đồ eda_01..04
├── docs/
│   ├── description/                       # Tài liệu đặc tả, thiết kế & lý thuyết thuật toán
│   │   ├── project_description.md
│   │   ├── project_design.md
│   │   └── algorithms/
│   │       ├── multilayer_perceptron.md
│   │       ├── random_forest_regressor.md
│   │       ├── decision_tree_regressor.md
│   │       └── linear_regression.md
│   ├── images/                            # 8 biểu đồ chuẩn (eda_01..04 & model_01..04)
│   └── report/                            # Bộ 6 trang báo cáo HTML đa trang liên kết nhau
│       ├── index.html
│       ├── 01_data_report.html
│       ├── 02_feature_pipeline_report.html
│       ├── 03_model_training_report.html
│       ├── 04_model_evaluation_report.html
│       └── run_log.html
├── logs/                                  # 5 tệp nhật ký độc lập (run_01..04_*.log & run_pipeline_*.log)
├── models/
│   ├── algorithms/                        # Gói 3 thuật toán hồi quy Scratch thuần NumPy
│   │   ├── __init__.py
│   │   ├── linear_regression.py
│   │   ├── decision_tree.py
│   │   └── random_forest.py
│   └── saved_models/                      # mlp_house_price.h5, *.joblib, best_model.joblib, preprocessor.joblib, metadata.json
├── notebooks/                             # Bộ 4 Jupyter Notebooks chuẩn sư phạm
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preprocessing_and_feature_engineering.ipynb
│   ├── 03_model_training_evaluation_and_explain.ipynb
│   └── demo.ipynb
├── outputs/
│   ├── evaluations/
│   │   └── benchmark_comparison.csv       # Bảng đối chuẩn 5 độ đo trên tập Test
│   └── stage_01.json ... stage_04.json    # Phong bì dữ liệu chuẩn Envelope Pattern
├── scripts/                               # Hệ thống kịch bản điều phối dòng lệnh
│   ├── common.py
│   ├── feature_engineering.py
│   ├── logger_utils.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── report_builder.py
│   ├── run_01_eda.py
│   ├── run_02_fe.py
│   ├── run_03_train.py
│   ├── run_04_eval.py
│   ├── run_pipeline.py
│   └── test_all_components.py
├── .gitignore
└── requirements.txt
```

---

### 4. HOW — CÁC NGUYÊN TẮC THIẾT KẾ CỐT LÕI (CORE PRINCIPLES)
1. **Nguyên lý Chống Rò rỉ Dữ liệu (Zero Data Leakage):**
   - Phân tách Train (80% — 404 mẫu) và Test (20% — 102 mẫu) trước khi tính toán bất kỳ giá trị thống kê nào.
   - Bộ chuẩn hóa `StandardScaler` chỉ thực hiện `fit_transform` trên tập Train để ghi nhận $\mu_{train}$ và $\sigma_{train}$. Tập Test chỉ được `transform` dựa trên bộ tham số này:
     $$X_{test\_scaled} = \frac{X_{test} - \mu_{train}}{\sigma_{train}}$$
2. **Cơ chế Ghi Nhật ký Độc lập & Đồng bộ (Dual-Stream Logging):**
   - Mỗi chặng khi chạy tạo file log riêng: `run_01_eda_*.log`, `run_02_fe_*.log`, `run_03_train_*.log`, `run_04_eval_*.log`.
   - Khi chạy qua `run_pipeline.py`, cờ `extra_handler` chia sẻ luồng stream ghi đồng thời vào `run_pipeline_*.log`, đảm bảo xuất đủ 5 files log.
3. **Tính Tái lập Tuyệt đối (Full Reproducibility):**
   - Cố định toàn bộ hạt giống ngẫu nhiên `RANDOM_STATE = 42` trên Python, NumPy, Scikit-learn và TensorFlow (`tf.random.set_seed(42)`).
