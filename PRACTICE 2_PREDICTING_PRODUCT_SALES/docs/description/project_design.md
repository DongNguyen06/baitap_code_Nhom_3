# THIẾT KẾ GIẢI PHÁP DỰ ÁN — BÀI THỰC HÀNH 2 (NHÓM 3)

*(Tài liệu này tập trung vào cách thức giải quyết bài toán theo 6 câu hỏi: Làm gì, Tại sao, Dùng gì, Khi nào, Ở đâu và Làm như thế nào — không lặp lại phần mô tả đề bài đã trình bày trong `project_description.md`.)*

---

## 1. WHAT — Cần làm những việc gì với bộ dữ liệu này?

Khi nhận tệp dữ liệu bán hàng thô (`128.975` dòng, `24` cột), nhóm chia công việc giải quyết bài toán thành 5 việc chính theo đúng trình tự:

1. **Khám phá dữ liệu ban đầu:** Chỉ đọc dữ liệu gốc để kiểm tra 24 cột (cột nào trống, cột nào vô ích), xem hình dạng phân phối doanh số, phát hiện đơn giá trị cao bất thường, xem xu hướng theo tháng/ngày/khu vực và tìm các cột bị trùng lặp thông tin.
2. **Làm sạch dữ liệu:** Bỏ các đơn bị hủy hoặc bị lỗi số lượng/số tiền, bỏ 12 cột không mang giá trị dự đoán, xóa các dòng bị trùng và điền giá trị thay thế cho các ô bị trống.
3. **Tạo đặc trưng và chuẩn bị đầu vào:** Rút ra 11 thông tin đầu vào gọn gàng (từ 10 cột nghiệp vụ), nén thang đo bằng hàm log, chia độc lập thành 2 tập (80% để học và 20% để kiểm tra), sau đó chuẩn hóa cột số và chuyển cột chữ sang dạng số.
4. **Huấn luyện và tối ưu 3 mô hình tự viết:** Tự cài đặt 3 thuật toán hồi quy bằng NumPy, kiểm tra độ ổn định bằng kiểm định chéo 5 lượt và cho máy tự dò bộ siêu tham số tốt nhất.
5. **Đánh giá và chạy thử thực tế:** Chấm điểm cả 3 mô hình trên tập kiểm tra độc lập bằng 5 độ đo theo đơn vị tiền thật INR, tự động chọn mô hình tốt nhất để đóng gói và chạy thử nhập đơn hàng mới.

---

## 2. WHY — Tại sao phải làm từng bước đó?

- **Tại sao phải khám phá trước khi làm sạch?**
  Giúp hiểu rõ tình trạng thật của dữ liệu (không sửa đè lên tệp gốc) và có căn cứ rõ ràng để **chỉ giữ 12 cột và bỏ 12 cột** trong 24 cột ban đầu theo 4 nhóm lý do:
  1. *5 cột hằng số / rác / trùng thông tin:* `currency` (100% là INR), `ship-country` (100% là IN), `Unnamed: 22` (cột rác), `fulfilled-by` (trống gần 70% và trùng 1-1 với kênh Merchant), `Sales Channel ` (sau khi lọc đơn hủy chỉ còn 100% Amazon.in).
  2. *2 cột mã định danh thuần túy:* `index` (số thứ tự) và `Order ID` (mã riêng của từng đơn hàng).
  3. *3 cột mã sản phẩm quá chi tiết:* `SKU` (7.195 mã), `ASIN` (7.190 mã), `Style` (1.377 mã) — quá rời rạc, dễ làm mô hình học thuộc từng mã lẻ trong khi `Category` (9 nhóm) và `Size` (11 cỡ) đã đại diện gọn hơn.
  4. *2 cột địa chỉ quá vụn:* `ship-city` (8.955 tên) và `ship-postal-code` (9.459 mã) — nhiều tên viết không đồng nhất, trong khi cột bang `ship-state` đã đại diện tốt khu vực giao hàng.

- **Tại sao phải lọc đơn hủy, xóa dòng trùng và điền khuyết theo từng dòng?**
  - Có `18.332` đơn bị hủy và `2.572` đơn thiếu hoặc có giá trị $\le 0$ — các đơn này không tạo doanh thu thật, giữ lại sẽ làm mô hình học sai.
  - Xóa `5.219` dòng trùng lặp **trước khi chia tập học/kiểm tra** giúp một đơn hàng không xuất hiện cùng lúc ở cả hai tập.
  - Điền khuyết theo quy tắc cố định từng dòng (`No_Promotion`, `Unshipped`, `Other`) mà không tính thống kê trên toàn bộ bảng giúp tránh rò rỉ thông tin từ tập kiểm tra sang tập học.

- **Tại sao không xóa các đơn giá trị cao mà lại dùng hàm log cho doanh số và số lượng?**
  - Qua kiểm tra có `3.743` đơn (`3,15%`) vượt ngưỡng `1.283 INR`, nhưng đây là đơn mua thật (đồ bộ đắt tiền hoặc mua nhiều món), không phải lỗi nhập liệu nên không được xóa.
  - Nén doanh số bằng `log(1 + Amount)` đưa độ lệch phải từ `0,89` về `0,15` (cân đối hơn nhiều).
  - Đồng thời nén số lượng bằng `log(1 + Qty)` vì **Doanh số = Số lượng × Đơn giá**; lấy log cả hai vế giúp quan hệ giữa số lượng và doanh số trở thành đường thẳng, tránh sai số bị thổi phồng mạnh khi đơn đặt nhiều sản phẩm.

- **Tại sao gom Top 10 bang + `Other` và bỏ cột `is_weekend`?**
  - Dữ liệu gốc có 69 cách ghi tên bang (chuẩn hóa chữ hoa còn 47 bang), nhưng riêng **Top 10 bang đã chiếm `78,56%` doanh thu**; gom 37 bang nhỏ còn lại vào `Other` giúp bảng đầu vào gọn gàng.
  - Cột `is_weekend` (cuối tuần) và `day_of_week` (thứ trong tuần) có mức tương quan tới **`0,80`** (trùng thông tin), nên bỏ `is_weekend` để tránh dư thừa.

- **Tại sao chọn 3 thuật toán này và kiểm định chéo 5 lượt?**
  - Ba thuật toán đi từ đơn giản đến nâng cao: đường thẳng tuyến tính (Hồi quy tuyến tính), chia nhánh theo điều kiện (Cây quyết định) và ghép nhiều cây lấy trung bình (Rừng ngẫu nhiên) — giúp so sánh công bằng xem mô hình nào hợp dữ liệu nhất.
  - Kiểm định chéo 5 lượt trên tập học (đổi ngược về cùng đơn vị tiền INR như tập kiểm tra) giúp kiểm tra độ ổn định và phát hiện sớm nếu mô hình bị học vẹt.

---

## 3. WHICH — Dùng công cụ, thuật toán và độ đo nào?

| Thành phần | Lựa chọn trong dự án | Lý do lựa chọn |
| :--- | :--- | :--- |
| **Ngôn ngữ & thư viện** | Python 3.10 (`Mikoto`), NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Joblib | Đầy đủ công cụ xử lý bảng dữ liệu, tính toán ma trận, vẽ biểu đồ và đóng gói mô hình. |
| **3 thuật toán tự viết** | 1. Hồi quy tuyến tính (`linear_regression.py`)<br>2. Cây quyết định hồi quy (`decision_tree.py`)<br>3. Rừng ngẫu nhiên hồi quy (`random_forest.py`) | Tự cài đặt phần học và dự đoán bằng NumPy để hiểu rõ bản chất; kế thừa lớp chuẩn của Scikit-learn để ghép vào dây chuyền tiền xử lý và tìm tham số tự động. |
| **5 độ đo đánh giá (đơn vị INR)** | **$R^2$** (mức độ giải thích dữ liệu, càng gần 1 càng tốt)<br>**RMSE** (sai số chuẩn INR, phạt nặng lỗi lệch lớn)<br>**MAE** (sai số trung bình mỗi đơn lệch bao nhiêu INR)<br>**MSE** (bình phương sai số trung bình)<br>**MAPE** (sai số lệch trung bình bao nhiêu %) | Bao quát cả mức độ khớp tổng thể ($R^2$), độ lệch tiền thật dễ hiểu (MAE, RMSE, MSE) lẫn tỷ lệ lệch phần trăm (MAPE); dùng chung 5 độ đo này ở cả bước kiểm định chéo và bước kiểm tra cuối. |
| **Tiêu chí chọn mô hình tốt nhất** | Tự động chọn mô hình có **$R^2$ cao nhất** trên tập kiểm tra (ưu tiên RMSE thấp hơn nếu hòa) | Khách quan, không gán cứng bằng tay trong code. |

---

## 4. WHEN — Các giai đoạn thực hiện

Dự án được chia thành **5 giai đoạn nối tiếp** (4 chặng xử lý tự động + 1 bước chạy thử tương tác):
1. **Giai đoạn 1 — Khám phá dữ liệu:** Chạy đọc dữ liệu thô, xuất 6 biểu đồ và báo cáo khám phá.
2. **Giai đoạn 2 — Làm sạch và tạo đặc trưng:** Lọc dữ liệu, tạo 11 đặc trưng, chia 80/20 và khớp bộ biến đổi trên tập học.
3. **Giai đoạn 3 — Huấn luyện và tìm siêu tham số:** Chạy kiểm định chéo 5 lượt (5 độ đo INR), dò siêu tham số tối ưu và huấn luyện lại trên 100% tập học.
4. **Giai đoạn 4 — Đánh giá và chọn mô hình:** Chấm 5 độ đo trên 20.571 đơn kiểm tra, vẽ 4 biểu đồ đánh giá và đóng gói mô hình tốt nhất.
5. **Giai đoạn 5 — Chạy thử dự đoán:** Mở sổ tay `notebooks/demo.ipynb` để nhập thử đơn hàng mới và xem kết quả dự đoán trực tiếp.

---

## 5. WHERE — Cây thư mục thực tế của dự án

```text
PRACTICE 2_PREDICTING_PRODUCT_SALES/
├── data/
│   ├── ML project_ Predicting Product Sales.pdf     # Đề bài thực hành gốc
│   ├── raw/
│   │   ├── Amazon Sale Report.csv                   # Dữ liệu gốc (128.975 dòng x 24 cột)
│   │   └── Amazon Sale Report.zip                   # Bản nén dự phòng
│   ├── processed/                                   # Dữ liệu sau Chặng 2 (sạch, train/test)
│   │   ├── clean_amazon_sales.csv                   # 102.852 dòng x 12 cột sạch
│   │   ├── train.csv / test.csv                     # 11 cột đầu vào + cột doanh số Amount
│   │   └── train_test_data.joblib                   # Gói nạp nhanh Train/Test cho Chặng 3-4
│   └── scripts/
│       ├── eda.py                                   # Các hàm thống kê và vẽ 6 biểu đồ khám phá
│       └── data_preprocessing.py                    # Nguồn làm sạch duy nhất cho script & notebook
├── docs/
│   ├── description/
│   │   ├── project_description.md                   # Mô tả tổng quan bài toán
│   │   ├── project_design.md                        # Bản thiết kế 5W1H này
│   │   └── algorithms/                              # Tài liệu tóm tắt ngắn 3 thuật toán
│   │       ├── linear_regression.md
│   │       ├── decision_tree_regressor.md
│   │       └── random_forest_regressor.md
│   ├── images/                                      # 6 ảnh EDA + 4 ảnh đánh giá mô hình
│   └── report/                                      # 6 trang báo cáo HTML tổng hợp
│       ├── index.html                               # Trang tổng quan
│       ├── 01_data_report.html                      # Báo cáo Chặng 1 (Khám phá dữ liệu)
│       ├── 02_feature_pipeline_report.html          # Báo cáo Chặng 2 (Làm sạch & Đặc trưng)
│       ├── 03_model_training_report.html            # Báo cáo Chặng 3 (Huấn luyện)
│       ├── 04_model_evaluation_report.html          # Báo cáo Chặng 4 (Đánh giá)
│       └── run_log.html                             # Nhật ký thực thi
├── logs/                                            # Tệp nhật ký chi tiết các lần chạy
├── models/
│   ├── algorithms/                                  # Mã nguồn 3 thuật toán tự viết bằng NumPy
│   │   ├── linear_regression.py
│   │   ├── decision_tree.py
│   │   └── random_forest.py
│   └── saved_models/                                # Các mô hình đã huấn luyện & metadata.json
├── notebooks/                                       # 4 sổ tay trực quan hóa khớp 100% kết quả script
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preprocessing_and_feature_engineering.ipynb
│   ├── 03_model_training_evaluation_and_explain.ipynb
│   └── demo.ipynb                                   # Chạy thử dự đoán đơn hàng mới
├── outputs/                                         # Kết quả tóm tắt gọn của 4 chặng (stage_01..04.json)
├── scripts/                                         # Các module xử lý và kịch bản chạy từng chặng
│   ├── common.py, logger_utils.py                   # Đường dẫn chung, lưu JSON gọn & ghi nhật ký
│   ├── feature_engineering.py                       # Tạo 11 đặc trưng & lắp bộ tiền xử lý
│   ├── model_training.py, model_evaluation.py       # Huấn luyện, kiểm định chéo & đánh giá
│   ├── report_builder.py                            # Tự động dựng 6 trang báo cáo HTML
│   ├── run_01_eda.py .. run_04_eval.py              # Kịch bản chạy riêng từng chặng
│   └── run_pipeline.py                              # Chạy trọn bộ 4 chặng bằng 1 lệnh
└── requirements.txt                                 # Danh sách thư viện cần thiết
```

**Đường đi Đầu vào ➔ Mô hình ➔ Đầu ra nằm ở đâu?**
- Xem dữ liệu bảng trực tiếp: `data/processed/train.csv` và `test.csv` (11 cột đầu vào + cột doanh số `Amount`).
- Xem hàm nhận đầu vào `X` và trả dự đoán `y_pred` trong code: `fit(X, y)` và `predict(X)` tại 3 tệp trong `models/algorithms/`.
- Xem chạy thử 1 đơn hàng mới ra số tiền INR: hàm `predict_product_sales()` trong `notebooks/demo.ipynb`.

---

## 6. HOW — Chi tiết triển khai 5 bước (Đầu vào ➔ Xử lý ➔ Đầu ra)

### Bước 1: Khám phá dữ liệu (`scripts/run_01_eda.py`)
- **Đầu vào:** `data/raw/Amazon Sale Report.csv` (`128.975` dòng, `24` cột).
- **Xử lý:** Kiểm tra tỷ lệ trống và số giá trị khác nhau của cả 24 cột (chốt giữ 12 cột, bỏ 12 cột); khảo sát phân phối `Amount` (trung bình `648,56 INR`, trung vị `605,00 INR`, độ lệch `0,89`); quét đơn giá trị cao (`3.743` đơn > `1.283 INR`); đối chiếu doanh thu theo ngành hàng (`Set` và `kurta` chiếm `76,98%`), kênh giao hàng (`Amazon` chiếm `69,12%`), 3 tháng đủ ngày (`Tháng 4–6/2022`), Top 10 bang (`78,56%`) và ma trận tương quan các biến số với `Amount` gốc (`day_of_week` và `is_weekend` tương quan `0,80`).
- **Đầu ra:** 6 ảnh `eda_01..06.png`, tệp `outputs/stage_01.json` và báo cáo `docs/report/01_data_report.html`.

### Bước 2: Làm sạch & Tạo đặc trưng (`scripts/run_02_fe.py`)
- **Đầu vào:** `data/raw/Amazon Sale Report.csv`.
- **Xử lý:** Lọc `18.332` đơn hủy, `2.572` đơn thiếu/$\le 0$, xóa `5.219` dòng trùng lặp, điền khuyết từng dòng → còn **`102.852` dòng sạch** (12 cột). Bỏ `Status`, giữ `Amount` làm biến mục tiêu (nén `log1p(Amount)`), và tạo **11 đặc trưng đầu vào**: 5 biến số (`log_qty`, `month`, `day_of_week`, `is_promoted`, `is_b2b`) và 6 biến phân loại (`Category`, `Size`, `Fulfilment`, `ship-service-level`, `Courier Status`, `state_grouped`). Loại `is_weekend`, chia 80% Train (`82.281` đơn) – 20% Test (`20.571` đơn), và chỉ khớp bộ chuẩn hóa (`StandardScaler`) + mã hóa (`OneHotEncoder`) trên tập Train → tạo ma trận đầu vào **42 cột số**.
- **Đầu ra:** `clean_amazon_sales.csv`, `train.csv`, `test.csv`, `train_test_data.joblib`, `preprocessor.joblib`, `outputs/stage_02.json` và `02_feature_pipeline_report.html`.

### Bước 3: Huấn luyện & Tìm siêu tham số (`scripts/run_03_train.py`)
- **Đầu vào:** `train_test_data.joblib` (`82.281` mẫu Train) và `preprocessor.joblib`.
- **Xử lý:** Đóng gói dây chuyền xử lý kèm 3 mô hình tự viết; chạy kiểm định chéo 5 lượt trên 100% tập Train (đổi ngược `expm1` ở từng lượt để chấm đủ 5 độ đo theo tiền INR); dò bộ siêu tham số tối ưu bằng `GridSearchCV` (3 lượt trên 10.000 mẫu đại diện), sau đó huấn luyện chính thức lại cả 3 mô hình trên 100% tập Train:
  - Hồi quy tuyến tính: `l2 = 0.001` (giữ `fit_intercept = True`).
  - Cây quyết định: `max_depth = 8`, `min_samples_split = 5`, `min_samples_leaf = 5`.
  - Rừng ngẫu nhiên: `n_estimators = 25`, `max_depth = 8`, `max_features = 0.7`, `min_samples_split = 10`, `min_samples_leaf = 3`.
- **Đầu ra:** `linear_regression.joblib`, `decision_tree.joblib`, `random_forest.joblib`, `outputs/stage_03.json` và `03_model_training_report.html`.

### Bước 4: Đánh giá trên tập kiểm tra (`scripts/run_04_eval.py`)
- **Đầu vào:** 3 mô hình đã huấn luyện và `20.571` mẫu Test độc lập.
- **Xử lý:** Dự đoán trên tập Test, đổi ngược `expm1` về đơn vị tiền INR, tính 5 độ đo và chọn tự động mô hình có $R^2$ cao nhất:
  - **Rừng ngẫu nhiên (Tốt nhất):** $R^2 = 0,4906$ | RMSE = `195,68 INR` | MAE = `139,17 INR` | MSE = `38.290,04` | MAPE = `20,66%` | Tốc độ: `0,095 ms/đơn`.
  - **Hồi quy tuyến tính:** $R^2 = 0,4898$ | RMSE = `195,83 INR` | MAE = `139,82 INR` | MSE = `38.348,21` | MAPE = `20,79%`.
  - **Cây quyết định:** $R^2 = 0,4890$ | RMSE = `195,99 INR` | MAE = `139,54 INR` | MSE = `38.411,09` | MAPE = `20,71%`.
  - Bóc tách Top 15 đặc trưng ảnh hưởng mạnh nhất (dẫn đầu là `Category_kurta`, `Category_Set`, `Category_Top`, `Category_Western Dress`, `log_qty`, khớp hoàn toàn với kết quả khám phá ở Bước 1).
- **Đầu ra:** `best_model.joblib`, `metadata.json`, 4 biểu đồ `model_01..04.png`, `outputs/stage_04.json` và `04_model_evaluation_report.html`.

### Bước 5: Chạy thử dự đoán tương tác (`notebooks/demo.ipynb`)
- **Đầu vào:** Thông tin một đơn hàng bất kỳ do người dùng nhập (ngành hàng, kích cỡ, số lượng, kênh giao, bang...).
- **Xử lý:** Kiểm tra hợp lệ đầu vào (số lượng > 0, không để trống ngành hàng), tự động biến đổi đặc trưng qua `prepare_sample_from_dict`, gọi mô hình dự đoán và đổi ngược `expm1` sang tiền INR.
- **Đầu ra:** Hiển thị trực tiếp doanh số dự đoán theo INR (kèm ước lượng VNĐ) và bảng đối chiếu kết quả giữa cả 3 mô hình tự viết.
