# THIẾT KẾ GIẢI PHÁP DỰ ÁN — BÀI THỰC HÀNH 2 (NHÓM 3)

*(Tài liệu này tập trung vào cách thức giải quyết bài toán theo 6 câu hỏi: Làm gì, Tại sao, Dùng gì, Khi nào, Ở đâu và Làm như thế nào — không lặp lại phần mô tả đề bài đã trình bày trong `project_description.md`.)*

---

## 1. WHAT — Cần làm những việc gì với bộ dữ liệu này?

Khi nhận tệp dữ liệu bán hàng thô (`128.975` dòng, `24` cột), nhóm chia công việc giải quyết bài toán thành 5 việc chính theo đúng trình tự:

1. **Khám phá dữ liệu thuần nguyên bản (EDA — chỉ đọc 100%):** Soi nguyên trạng 24 cột gốc (không lọc dòng, không biến đổi log, không tự chế thêm cột mới), kiểm tra phân phối `Amount` gốc, quét ngoại lai IQR, đo mức phân tách $\eta^2$ trên đủ cả 8 cột phân loại gốc, xem xu hướng theo tháng / 7 thứ trong tuần / Top 10 bang và kiểm tra tương quan của đúng 3 biến số/nhị phân gốc (`Qty`, `B2B`, `Amount`).
2. **Làm sạch dữ liệu và lọc bỏ cột không có tác dụng:** Loại đơn bị hủy hoặc lỗi/0 đồng, cắt bỏ 15 cột vô ích theo 5 nhóm lý do từ bằng chứng EDA (giữ đúng 9 cột sạch), khử bản ghi trùng lặp và điền khuyết theo từng dòng.
3. **Tạo đặc trưng và chuẩn bị đầu vào:** Trích xuất đúng 7 đặc trưng đầu vào (từ `Date` chỉ tách `month`, nén `log_qty = log1p(Qty)` & `log1p(Amount)`), chia độc lập 80% Train – 20% Test, sau đó chuẩn hóa cột số và mã hóa One-Hot cột chữ chỉ khớp trên tập Train (`35` cột số).
4. **Huấn luyện và tối ưu 3 mô hình tự viết:** Tự cài đặt 3 thuật toán hồi quy bằng NumPy, chạy kiểm định chéo 5 lượt (5-Fold CV) và dò siêu tham số qua `GridSearchCV` với nhật ký tiến độ chi tiết từng mô hình `[1/3] → [3/3]`.
5. **Đánh giá và chạy thử thực tế:** Chấm điểm cả 3 mô hình trên 20.570 đơn kiểm tra độc lập bằng 5 độ đo theo đơn vị tiền thật INR, tự động chọn mô hình tốt nhất để đóng gói và chạy thử nhập đơn hàng mới.

---

## 2. WHY — Tại sao phải làm từng bước đó?

- **Tại sao tách rạch ròi EDA nguyên bản (Chặng 1) và Lọc cột / Biến đổi (Chặng 2)?**
  - Chặng 1 chỉ đọc 100% dữ liệu thô để trưng ra bằng chứng khách quan, không làm hộ phép biến đổi `log1p` hay tự tạo cột mới gây sai quy trình.
  - Chặng 2 thực thi cắt bỏ đúng **15 cột không có tác dụng theo 5 nhóm lý do** và giữ lại **9 cột có ích**:
    1. *5 cột hằng số / rác / trùng 1-1:* `currency` (100% là INR), `ship-country` (100% là IN), `Unnamed: 22` (cột rác), `fulfilled-by` (trống `69,55%` và trùng `100%` với `Fulfilment = Merchant`), `Sales Channel ` (100% `Amazon.in` trên các đơn có doanh số).
    2. *2 cột mã định danh thuần túy:* `index` (số thứ tự) và `Order ID` (mã riêng từng đơn hàng).
    3. *3 cột mã sản phẩm quá chi tiết:* `SKU` (7.195 mã), `ASIN` (7.190 mã), `Style` (1.377 mã) — đã có `Category` (9 nhóm) và `Size` (11 cỡ) đại diện gọn hơn.
    4. *2 cột địa chỉ quá vụn:* `ship-city` (8.955 tên) và `ship-postal-code` (9.459 mã) — đã có cột bang `ship-state` đại diện.
    5. *3 cột không tạo chênh lệch giá trị đơn / trùng lặp / phát sinh sau đặt hàng (từ bằng chứng $\eta^2$ ở EDA):* `Fulfilment` ($\eta^2 = 0,0000$, TB Amazon `649,5` ≈ Merchant `646,5 INR`), `ship-service-level` ($\eta^2 = 0,0016$, trùng tới `99,16%` thô / `99,94%` sạch với `Fulfilment`), `Courier Status` ($\eta^2 = 0,0005$, trên `99%` đơn sạch là `Shipped` và là trạng thái bàn giao sau đặt đơn).

- **Tại sao từ `Date` chỉ tách `month`, không tách `day_of_week` hay `is_weekend`?**
  - Biểu đồ EDA theo thời gian chứng minh rõ: doanh số TB thay đổi theo tháng (Tháng 4: `626,0 INR` → Tháng 5–6: `661,5–663,4 INR`), trong khi **7 ngày trong tuần phẳng lì** (`645,5–651,1 INR`, chênh chưa tới `0,4%`). Do đó chỉ giữ `month`, bỏ hẳn thứ trong tuần giúp 4 đặc trưng số giữ lại hoàn toàn độc lập (`0` cặp đa cộng tuyến `|r| > 0,6`).

- **Tại sao phải lọc đơn hủy, xóa dòng trùng và điền khuyết theo từng dòng?**
  - Dữ liệu thô có `18.332` đơn `Cancelled` (`14,21%`) và `2.572` đơn thiếu hoặc `Amount ≤ 0` / `Qty ≤ 0` — các đơn này không tạo doanh thu thật.
  - Xóa `5.223` dòng trùng lặp **trước khi chia tập 80/20** bảo đảm số mẫu giao nhau giữa Train và Test bằng `0`.
  - Điền khuyết theo quy tắc cố định từng dòng (`No_Promotion`, `Other`) mà không tính thống kê toàn tập giúp chống rò rỉ dữ liệu.

- **Tại sao không xóa các đơn giá trị cao mà lại dùng hàm log ở Chặng 2?**
  - Quét IQR trên `Amount` gốc cho thấy `3.600` đơn (`2,97%`) vượt ngưỡng `1.296,5 INR`, nhưng đây là đơn mua thật (đồ bộ đắt tiền hoặc đặt nhiều sản phẩm), không phải lỗi nhập liệu nên giữ nguyên.
  - Vì phân phối `Amount` gốc bị lệch phải (TB `648,56 INR` > Trung vị `605,00 INR`, đuôi kéo tới `5.584 INR`) và **Doanh số = Số lượng × Đơn giá**, Chặng 2 áp dụng đồng bộ `log1p(Amount)` và `log_qty = log1p(Qty)` để thu hẹp đuôi lệch phải và đưa quan hệ số lượng–doanh số về dạng tuyến tính.

- **Tại sao gom Top 10 bang + `Other` và chọn 3 thuật toán này?**
  - Cột `ship-state` gốc có `69` cách viết hoa/thường (quy về chữ hoa còn `47` bang/vùng), riêng **Top 10 bang đã chiếm `78,56%`** tổng doanh thu; gom 37 bang nhỏ còn lại vào `Other` giúp bảng đầu vào gọn gàng (`35` cột sau One-Hot).
  - Ba thuật toán đi từ đơn giản đến nâng cao (Hồi quy tuyến tính → Cây quyết định → Rừng ngẫu nhiên) kết hợp 5-Fold CV trên cùng thang tiền thật INR giúp so sánh công bằng và kiểm soát overfitting.

---

## 3. WHICH — Dùng công cụ, thuật toán và độ đo nào?

| Thành phần | Lựa chọn trong dự án | Lý do lựa chọn |
| :--- | :--- | :--- |
| **Ngôn ngữ & thư viện** | Python 3.10 (`Mikoto`), NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Joblib | Đầy đủ công cụ xử lý bảng dữ liệu, tính toán ma trận, vẽ biểu đồ và đóng gói mô hình. |
| **3 thuật toán tự viết** | 1. Hồi quy tuyến tính (`linear_regression.py`)<br>2. Cây quyết định hồi quy (`decision_tree.py`)<br>3. Rừng ngẫu nhiên hồi quy (`random_forest.py`) | Tự cài đặt phần học và dự đoán bằng NumPy để nắm rõ bản chất; kế thừa lớp chuẩn Scikit-learn để ghép vào `Pipeline` và `GridSearchCV`. |
| **5 độ đo đánh giá (đơn vị INR)** | **$R^2$** (mức giải thích dữ liệu, càng gần 1 càng tốt)<br>**RMSE** (sai số chuẩn INR, phạt nặng lỗi lệch lớn)<br>**MAE** (sai số trung bình mỗi đơn lệch bao nhiêu INR)<br>**MSE** (bình phương sai số trung bình)<br>**MAPE** (sai số lệch trung bình bao nhiêu %) | Bao quát cả độ khớp tổng thể ($R^2$), độ lệch tiền thật (MAE, RMSE, MSE) lẫn sai số phần trăm (MAPE); dùng thống nhất ở cả 5-Fold CV (Chặng 3) và Test (Chặng 4). |
| **Tiêu chí chọn mô hình tốt nhất** | Tự động chọn mô hình có **$R^2$ cao nhất** trên tập kiểm tra (ưu tiên RMSE thấp hơn nếu hòa) | Khách quan, không gán cứng bằng tay trong code. |

---

## 4. WHEN — Các giai đoạn thực hiện

Dự án được chia thành **5 giai đoạn nối tiếp** (4 chặng xử lý tự động + 1 bước chạy thử tương tác):
1. **Giai đoạn 1 — Khám phá dữ liệu thuần nguyên bản:** Đọc 100% tệp thô, xuất 6 biểu đồ gốc và báo cáo khám phá.
2. **Giai đoạn 2 — Làm sạch và tạo 7 đặc trưng:** Lọc dữ liệu lỗi, cắt bỏ 15 cột thừa, trích xuất 7 đặc trưng, chia 80/20 và khớp bộ tiền xử lý chỉ trên Train (`35` cột số).
3. **Giai đoạn 3 — Huấn luyện và tìm siêu tham số:** Chạy 5-Fold CV (5 độ đo INR), dò `GridSearchCV` có log tiến độ `[1/3] → [3/3]` và huấn luyện lại trên 100% tập Train (`82.278` mẫu).
4. **Giai đoạn 4 — Đánh giá và chọn mô hình:** Chấm 5 độ đo trên `20.570` đơn kiểm tra độc lập, vẽ 4 biểu đồ đánh giá và đóng gói mô hình tốt nhất.
5. **Giai đoạn 5 — Chạy thử dự đoán:** Mở `notebooks/demo.ipynb` để nhập đơn hàng mới theo 7 đặc trưng và đối chiếu kết quả dự đoán giữa cả 3 mô hình.

---

## 5. WHERE — Cây thư mục thực tế của dự án

```text
PRACTICE 2_PREDICTING_PRODUCT_SALES/
├── data/                     # Tệp đề bài gốc (PDF) và các thư mục dữ liệu
│   ├── raw/                  # Dữ liệu gốc Amazon Sale Report.csv (128.975 dòng × 24 cột, chỉ đọc)
│   ├── processed/            # Dữ liệu sạch (9 cột), tập train/test (7 đặc trưng) và gói joblib
│   └── scripts/              # Các module EDA thuần gốc và làm sạch dữ liệu dùng chung
├── docs/
│   ├── description/          # Mô tả dự án, thiết kế giải pháp và lý thuyết 3 thuật toán
│   ├── images/               # 10 biểu đồ PNG (6 biểu đồ EDA gốc và 4 biểu đồ đánh giá mô hình)
│   └── report/               # 6 báo cáo HTML tổng hợp tự chứa (nhúng ảnh Base64)
├── logs/                     # Nhật ký thực thi chi tiết từng chặng và pipeline tổng
├── models/
│   ├── algorithms/           # 3 thuật toán hồi quy tự viết bằng NumPy (Linear, Decision Tree, Random Forest)
│   └── saved_models/         # 6 tệp mô hình (.joblib), bộ tiền xử lý và metadata.json đã lưu
├── notebooks/                # Các tệp .ipynb trực quan quá trình thực thi (EDA → FE → Train/Eval → Demo)
├── outputs/                  # Các tệp JSON lưu kết quả trung gian qua 4 chặng (stage_01..04)
├── scripts/                  # Các kịch bản tạo đặc trưng, huấn luyện, đánh giá, dựng báo cáo và chạy toàn trình
├── .gitignore                # Cấu hình bỏ qua tệp tạm khi dùng Git
└── requirements.txt          # Danh sách thư viện Python cần cài đặt
```

**Đường đi Đầu vào ➔ Mô hình ➔ Đầu ra nằm ở đâu?**
- Xem dữ liệu bảng trực tiếp: `data/processed/train.csv` và `test.csv` (7 đặc trưng đầu vào + cột doanh số `Amount`).
- Xem hàm nhận đầu vào `X` và trả dự đoán `y_pred` trong code: `fit(X, y)` và `predict(X)` tại 3 tệp trong `models/algorithms/`.
- Xem chạy thử 1 đơn hàng mới ra số tiền INR: hàm `predict_product_sales()` trong `notebooks/demo.ipynb`.

---

## 6. HOW — Chi tiết triển khai 5 bước (Đầu vào ➔ Xử lý ➔ Đầu ra)

### Bước 1: Khám phá dữ liệu thuần nguyên bản (`scripts/run_01_eda.py`)
- **Đầu vào:** `data/raw/Amazon Sale Report.csv` (`128.975` dòng, `24` cột — gồm 4 cột số, 1 bool, 19 cột chữ).
- **Xử lý:** Khảo sát nguyên trạng 24 cột (không biến đổi log, không thêm cột lạ): phát hiện `18.332` đơn `Cancelled`, `7.795` ô `Amount` trống, `2.343` đơn `Amount = 0`, `12.807` đơn `Qty = 0`; phân phối `Amount` gốc lệch phải (TB `648,56 INR`, trung vị `605,00 INR`, ngưỡng IQR `1.296,5 INR` với `3.600` đơn = `2,97%`); đo $\eta^2$ đủ 8 cột phân loại gốc (`Category = 0,3908`, `promotion-ids = 0,0159`, `ship-state = 0,0109`, `Size = 0,0088`, còn `ship-service-level / Courier Status / B2B / Fulfilment ≤ 0,0016`, `Fulfilment ↔ ship-service-level` trùng `99,16%`); theo thời gian chỉ `month` thay đổi (`626,0 → 663,4 INR`) còn 7 thứ phẳng lì (`645,5–651,1 INR`); Top 10 bang chiếm `78,56%`; ma trận tương quan `3×3` thuần 3 cột số/bool gốc (`Qty`, `B2B`, `Amount`).
- **Đầu ra:** 6 ảnh `eda_01..06.png`, tệp `outputs/stage_01.json` và báo cáo `docs/report/01_data_report.html`.

### Bước 2: Làm sạch & Tạo 7 đặc trưng chuẩn EDA (`scripts/run_02_fe.py`)
- **Đầu vào:** `data/raw/Amazon Sale Report.csv`.
- **Xử lý:** Lọc `18.332` đơn hủy, `2.572` đơn thiếu/$\le 0$, cắt bỏ 15 cột thuộc 5 nhóm (giữ 9 cột sạch), xóa `5.223` dòng trùng lặp, điền khuyết từng dòng → còn **`102.848` dòng sạch** (9 cột). Bỏ `Status`, lấy `Amount` làm biến mục tiêu (nén `log1p(Amount)`), và trích xuất đúng **7 đặc trưng đầu vào**: 4 biến số (`log_qty`, `month`, `is_promoted`, `is_b2b`) và 3 biến phân loại (`Category`, `Size`, `state_grouped`). Kiểm tra đa cộng tuyến (`0` cặp `|r| > 0,6`), chia 80% Train (`82.278` đơn) – 20% Test (`20.570` đơn, trùng lặp = `0`), và khớp `StandardScaler` + `OneHotEncoder` chỉ trên tập Train → ma trận đầu vào **35 cột số** (`4` số + `31` One-Hot).
- **Đầu ra:** `clean_amazon_sales.csv`, `train.csv`, `test.csv`, `train_test_data.joblib`, `preprocessor.joblib`, `outputs/stage_02.json` và `02_feature_pipeline_report.html`.

### Bước 3: Huấn luyện & Tìm siêu tham số (`scripts/run_03_train.py`)
- **Đầu vào:** `train_test_data.joblib` (`82.278` mẫu Train × `7` đặc trưng) và `preprocessor.joblib`.
- **Xử lý:** Đóng gói `Pipeline` kèm 3 mô hình tự viết; chạy 5-Fold CV trên 100% tập Train (đổi ngược `expm1` từng fold để chấm đủ 5 độ đo theo INR); dò bộ siêu tham số tối ưu qua `GridSearchCV` (3-Fold trên `10.000` mẫu đại diện, in log tiến độ `[1/3] → [3/3]`), chấm lại 5-Fold CV rồi huấn luyện chính thức trên 100% Train:
  - **Hồi quy tuyến tính:** `l2 = 0.001` | 5-Fold CV: $R^2 = 0,4840$, RMSE = `194,48 INR`, MAE = `139,89 INR`, MAPE = `20,91%`.
  - **Cây quyết định:** `max_depth = 6`, `min_samples_split = 5`, `min_samples_leaf = 5` | 5-Fold CV: $R^2 = 0,4807$, RMSE = `195,12 INR`, MAE = `139,74 INR`, MAPE = `20,88%`.
  - **Rừng ngẫu nhiên:** `n_estimators = 25`, `max_depth = 8`, `max_features = 0.7`, `min_samples_split = 10`, `min_samples_leaf = 3` | 5-Fold CV: $R^2 = 0,4859$, RMSE = `194,13 INR`, MAE = `139,21 INR`, MAPE = `20,78%`.
- **Đầu ra:** `linear_regression.joblib`, `decision_tree.joblib`, `random_forest.joblib`, `outputs/stage_03.json` và `03_model_training_report.html`.

### Bước 4: Đánh giá trên tập kiểm tra (`scripts/run_04_eval.py`)
- **Đầu vào:** 3 mô hình đã huấn luyện và `20.570` mẫu Test độc lập.
- **Xử lý:** Dự đoán trên tập Test, đổi ngược `expm1` về đơn vị tiền INR, tính 5 độ đo và chọn tự động mô hình có $R^2$ cao nhất:
  - **Rừng ngẫu nhiên (Tốt nhất):** $R^2 = 0,4807$ | RMSE = `196,18 INR` | MAE = `140,67 INR` | MSE = `38.488,48` | MAPE = `20,78%` | Tốc độ: `0,065 ms/đơn`.
  - **Hồi quy tuyến tính:** $R^2 = 0,4758$ | RMSE = `197,10 INR` | MAE = `141,46 INR` | MSE = `38.846,73` | MAPE = `20,92%`.
  - **Cây quyết định:** $R^2 = 0,4747$ | RMSE = `197,30 INR` | MAE = `141,38 INR` | MSE = `38.928,98` | MAPE = `20,90%`.
  - Bóc tách Top 15 đặc trưng ảnh hưởng mạnh nhất (dẫn đầu là `Category_kurta`, `Category_Set`, `Category_Top`, `Category_Western Dress`, `log_qty`, `Size_6XL`, `month`, `is_promoted` — khớp hoàn toàn với kết quả EDA ở Bước 1).
- **Đầu ra:** `best_model.joblib`, `metadata.json`, 4 biểu đồ `model_01..04.png`, `outputs/stage_04.json` và `04_model_evaluation_report.html`.

### Bước 5: Chạy thử dự đoán tương tác (`notebooks/demo.ipynb`)
- **Đầu vào:** Thông tin đơn hàng mới theo đúng 7 đặc trưng đầu vào (`Category`, `Size`, `Qty`, `ship-state`, `month`, `is_promoted`, `is_b2b`).
- **Xử lý:** Kiểm tra hợp lệ đầu vào (`Qty > 0`, không để trống `Category`), gọi `prepare_sample_from_dict` tạo bảng 7 đặc trưng, gọi mô hình dự đoán và đổi ngược `expm1` về tiền INR.
- **Đầu ra:** Hiển thị trực tiếp doanh số dự đoán theo INR (kèm ước lượng VNĐ) và bảng đối chiếu kết quả giữa cả 3 mô hình tự viết.
