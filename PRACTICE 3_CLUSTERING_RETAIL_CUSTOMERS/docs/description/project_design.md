# THIẾT KẾ GIẢI PHÁP DỰ ÁN — BÀI THỰC HÀNH 3 (NHÓM 3)

*(Tài liệu này trình bày cách thiết kế và triển khai giải pháp theo 6 câu hỏi: Làm gì, Tại sao, Dùng gì, Khi nào, Ở đâu và Làm như thế nào — không lặp lại phần mô tả đề bài trong `project_description.md`.)*

---

## 1. WHAT — Cần làm những việc gì với bộ dữ liệu này?

Khi tiếp nhận tệp `Mall_Customers.csv` (`200` dòng × `5` cột), nhóm tổ chức giải pháp thành 5 bước nối tiếp:

1. **Khám phá dữ liệu thô (Read-Only):** Kiểm tra đầy đủ 5 cột (khuyết thiếu, trùng lặp, số giá trị duy nhất), xem phân phối 3 biến số, so sánh theo giới tính, xu hướng theo độ tuổi, biểu đồ phân tán 2 chiều và ma trận tương quan Pearson.
2. **Làm sạch và chuẩn hóa thang đo:** Đổi tên cột gọn không dấu cách, kiểm định phạm vi hợp lệ, mã hóa nhị phân cột `Gender`, đưa các biến số về cùng thang đo bằng `StandardScaler` và dựng sẵn 3 không gian đặc trưng (`2D`, `3D`, `4D`).
3. **Huấn luyện 3 thuật toán tự viết và thử nghiệm tham số:** Tự cài đặt `K-Means`, `Hierarchical Agglomerative` và `DBSCAN` bằng NumPy; thử nghiệm chọn không gian (`2D / 3D / 4D`), chọn số cụm `K = 2..10`, chọn phép liên kết (`ward / complete / average`) và quét lưới `(eps, min_samples)` trên cùng đủ 3 độ đo nội tại.
4. **Đánh giá, chọn mô hình tốt nhất và lập hồ sơ 5 nhóm khách hàng:** Tổng hợp kết quả 3 mô hình, tự động chọn mô hình tốt nhất trong nhóm phân cụm đủ `200` khách hàng, vẽ 4 đồ thị chuyên sâu (Elbow/Silhouette, bản đồ 2D K-Means, cây Dendrogram, bản đồ DBSCAN) và nhận diện tự động 5 nhóm Persona kèm chiến lược bán lẻ.
5. **Chạy thử phân nhóm khách hàng mới:** Dùng sổ tay `notebooks/demo.ipynb` nạp mô hình và bộ chuẩn hóa đã lưu để gán phân khúc trực quan cho khách hàng mới theo thời gian thực.

---

## 2. WHY — Tại sao thiết kế từng bước như vậy?

- **Tại sao chỉ giữ 4 cột đặc trưng và loại `CustomerID`?**
  - `CustomerID` là mã tăng dần từ `1` đến `200` (`200` giá trị duy nhất), hoàn toàn không phản ánh hành vi mua sắm nên loại khỏi ma trận đầu vào.
  - 4 cột còn lại (`Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`) đều sạch 100% (`0` khuyết thiếu, `0` trùng lặp) và không có cặp nào bị trùng lặp thông tin (hệ số tương quan Pearson mạnh nhất chỉ `r = -0,327` giữa `Age` và `Spending Score`).

- **Tại sao không xóa 2 khách thu nhập `137 k$` và không nén `log1p`?**
  - Hai điểm vượt ngưỡng IQR là `CustomerID=199` (Nam, `32` tuổi, `137 k$`, chi tiêu `18`) và `CustomerID=200` (Nam, `30` tuổi, `137 k$`, chi tiêu `83`) — đây là 2 khách hàng thật có hành vi đối lập nên giữ nguyên để không mất thông tin.
  - Cả 3 biến số đều có `|độ lệch| < 0,5` (trung bình sát trung vị) nên không cần biến đổi `log1p`.

- **Tại sao bắt buộc chuẩn hóa bằng `StandardScaler` và không chia `train.csv` / `test.csv`?**
  - `Annual Income` (`15–137 k$`), `Spending Score` (`1–99`) và `Age` (`18–70`) khác nhau về đơn vị và biên độ; `StandardScaler` đưa mọi chiều về `Mean = 0, Std = 1` để không biến nào lấn át khoảng cách Euclidean (và không bị 2 khách `137 k$` nén bẹp phần còn lại như `MinMaxScaler`).
  - Đây là bài toán **học không giám sát không có nhãn đúng** và chỉ có `200` mẫu; nếu cắt bớt tập test sẽ làm loãng mật độ của DBSCAN và biến dạng cây của Hierarchical, đồng thời 2 thuật toán này không có bước `predict` cho tập kiểm tra độc lập. Do đó toàn bộ `200` mẫu sạch được lưu trong `clean_customers.csv` và chấm bằng 3 độ đo nội tại.

- **Tại sao chuẩn hóa đủ `Age, Income, Spending, Gender` nhưng chọn không gian `2D` làm không gian chính?**
  - Thử nghiệm định lượng cả 3 thuật toán × 3 độ đo cho thấy **`2D (Income + Spending)` thắng tuyệt đối** (K-Means `Sil = 0,5547`, Hierarchical `0,5538`, DBSCAN `0,5577` trên 6 cụm gọn). Khi thêm `Age` (`3D`: K-Means tụt còn `0,4166`, Hierarchical `0,3900`, DBSCAN `0,2815`) và `Gender_Code` (`4D`: K-Means còn `0,3178`, Hierarchical `0,2870`, DBSCAN vỡ thành `18` cụm nhỏ + `49` nhiễu), khoảng cách bị loãng làm mờ ranh giới cụm.
  - Ngoài ra, `Income` và `Spending` có tương quan `r = 0,010` (hai chiều thông tin bổ sung độc lập nhau), tạo cấu trúc 5 vùng rất rõ trên mặt phẳng 2D.

- **Tại sao chọn 3 thuật toán đại diện và thêm `n_init = 10` cho K-Means?**
  - 3 thuật toán đại diện 3 trường phái phân cụm khác nhau: dựa trên tâm cụm (`K-Means`), phân cấp hình cây (`Hierarchical`) và dựa trên mật độ (`DBSCAN`).
  - Thêm `n_init = 10` (chạy 10 lần khởi tạo `k-means++`, giữ nghiệm WCSS nhỏ nhất) giúp K-Means tránh rơi vào cực tiểu cục bộ khi quét `K = 2..10` (điển hình ở `K = 3`: WCSS giảm từ `230,01` xuống nghiệm tối ưu `157,70`).

- **Tại sao nhận diện 5 Persona tự động từ tọa độ `(Thu nhập TB, Chi tiêu TB)` thay vì gán cứng theo số cụm?**
  - Số thứ tự nhãn cụm `0..4` của K-Means có thể đổi vị trí giữa các lần khởi tạo; hàm `build_persona_map()` phân loại tự động theo tọa độ trung bình của từng cụm và dùng chung cho Chặng 4 lẫn `demo.ipynb`, đảm bảo tên nhóm và chiến lược bán lẻ luôn khớp 100%.

---

## 3. WHICH — Dùng công cụ, thuật toán và độ đo nào?

| Thành phần | Lựa chọn trong dự án | Lý do lựa chọn |
| :--- | :--- | :--- |
| **Ngôn ngữ & thư viện** | Python 3.10 (`Mikoto`), NumPy, Pandas, Scikit-learn, SciPy, Matplotlib, Seaborn, Joblib | Đáp ứng đầy đủ xử lý bảng, tính ma trận khoảng cách, vẽ Dendrogram và đóng gói mô hình. |
| **3 thuật toán tự viết** | 1. K-Means (`k_means.py`)<br>2. Hierarchical Agglomerative (`hierarchical.py`)<br>3. DBSCAN (`dbscan.py`) | Tự cài đặt lõi thuật toán bằng NumPy để làm chủ công thức; kế thừa `BaseEstimator, ClusterMixin` cho giao diện thống nhất. |
| **3 độ đo đánh giá chung** | **Silhouette Score** ($\uparrow$, càng gần 1 càng tốt)<br>**Davies–Bouldin Index — DBI** ($\downarrow$, càng nhỏ càng tốt)<br>**Calinski–Harabasz Score — CH** ($\uparrow$, càng lớn càng tốt) | Đánh giá đầy đủ cả độ gọn trong cụm lẫn độ tách biệt giữa các cụm mà không cần nhãn thật; áp dụng thống nhất cho cả bước quét tham số lẫn đánh giá cuối. |
| **Công cụ chọn tham số riêng** | K-Means: **Elbow (WCSS)** + 3 độ đo (`K = 2..10`)<br>Hierarchical: **Dendrogram** + thử `ward / complete / average`<br>DBSCAN: **Quét lưới** `(eps, min_samples)` giới hạn nhiễu $\le 25\%$ | Phù hợp với cơ chế hoạt động riêng của từng trường phái thuật toán. |
| **Tiêu chí chọn mô hình tốt nhất** | Tự động chọn mô hình có **Silhouette cao nhất** (ưu tiên DBI thấp hơn nếu hòa) trong nhóm phân cụm đủ `200/200` khách (`K-Means` vs `Hierarchical`) | Khách quan, công bằng cùng mặt bằng 200 mẫu và đảm bảo có hàm `predict()` cho `demo.ipynb` (DBSCAN loại `23` điểm nhiễu nên dùng bổ trợ phát hiện ngoại lai). |

---

## 4. WHEN — Các giai đoạn thực hiện

| Giai đoạn | Nhiệm vụ chính | Đầu ra cốt lõi | Thời lượng thực tế |
| :---: | :--- | :--- | :---: |
| **Chặng 01** | Khám phá dữ liệu gốc (EDA Read-Only) | `eda_01..05.png`, `stage_01.json`, `01_data_report.html` | ~3,3s |
| **Chặng 02** | Làm sạch, mã hóa `Gender` và chuẩn hóa `StandardScaler` | `clean_customers.csv`, `stage_02.json`, `02_feature_pipeline_report.html` | ~0,03s |
| **Chặng 03** | Khảo sát `2D/3D/4D`, quét tham số & huấn luyện 3 mô hình Scratch | 6 tệp tại `models/saved_models/`, `stage_03.json`, `03_model_training_report.html` | ~61,9s |
| **Chặng 04** | Đánh giá 3 mô hình, vẽ 4 đồ thị & lập hồ sơ 5 Persona tự động | `model_01..04.png`, `stage_04.json`, `04_model_evaluation_report.html`, `index.html`, `run_log.html` | ~1,5s |
| **Chặng 05** | Thử nghiệm phân nhóm khách hàng mới trực quan | `notebooks/demo.ipynb` | Tức thời |

---

## 5. WHERE — Cây thư mục thực tế của dự án

```text
PRACTICE 3_CLUSTERING_RETAIL_CUSTOMERS/
├── data/
│   ├── raw/                  # Dữ liệu gốc Mall_Customers.csv (200 dòng × 5 cột, chỉ đọc)
│   ├── processed/            # Dữ liệu sạch clean_customers.csv sau Chặng 2
│   └── scripts/              # Các module EDA và làm sạch dữ liệu
├── docs/
│   ├── description/          # Mô tả dự án, thiết kế giải pháp và lý thuyết 3 thuật toán
│   ├── images/               # 9 biểu đồ PNG (5 biểu đồ EDA và 4 biểu đồ đánh giá)
│   └── report/               # 6 báo cáo HTML tổng hợp tự chứa (nhúng ảnh Base64)
├── logs/                     # Nhật ký thực thi chi tiết từng chặng và pipeline tổng
├── models/
│   ├── algorithms/           # Các tệp thuật toán phân cụm tự viết (K-Means, Hierarchical, DBSCAN)
│   └── saved_models/         # 6 tệp mô hình (.joblib), bộ chuẩn hóa và metadata.json đã lưu
├── notebooks/                # Các tệp .ipynb trực quan quá trình thực thi (EDA → FE → Train/Eval → Demo)
├── outputs/                  # Các tệp JSON lưu kết quả trung gian qua 4 chặng (stage_01..04)
├── scripts/                  # Các kịch bản tạo đặc trưng, huấn luyện, đánh giá, dựng báo cáo và chạy toàn trình
├── .gitignore                # Cấu hình bỏ qua tệp tạm khi dùng Git
└── requirements.txt          # Danh sách thư viện Python cần cài đặt
```

- **Vị trí dữ liệu đầu vào:** `data/raw/Mall_Customers.csv` (thô) và `data/processed/clean_customers.csv` (đã làm sạch).
- **Vị trí mô hình và bộ chuẩn hóa:** `models/saved_models/` (`6` tệp `.joblib` và `metadata.json`).
- **Vị trí đầu ra và báo cáo:** `outputs/stage_01..04.json`, `docs/images/*.png`, `docs/report/*.html` và `logs/*.log`.

---

## 6. HOW — Quy trình thực hiện từng bước (Đầu vào → Xử lý → Đầu ra)

1. **Chặng 1 — Khám phá dữ liệu (`scripts/run_01_eda.py`):**
   - *Đầu vào:* `data/raw/Mall_Customers.csv` (`200` dòng × `5` cột).
   - *Xử lý:* Kiểm toán 5 cột (`0` khuyết, `0` trùng), tính thống kê đơn biến (`Age`: TB `38,85`, tập trung dày `20–50` tuổi; `Income`: TB `60,56 k$`, `2` ngoại lai thật `137 k$`; `Spending`: TB `50,20`), so sánh giới tính (trung vị thu nhập Nam `62,5 k$` vs Nữ `60,0 k$`, chi tiêu cùng `50,0`), so sánh độ tuổi (`< 40` tuổi TB `59,91` vs `≥ 40` tuổi TB `36,80`), tính tương quan Pearson (`Income ↔ Spending: r = 0,010`, `Age ↔ Spending: r = -0,327`).
   - *Đầu ra:* 5 biểu đồ `eda_01..05.png`, `outputs/stage_01.json`, `docs/report/01_data_report.html`.

2. **Chặng 2 — Tiền xử lý và chuẩn hóa đặc trưng (`scripts/run_02_fe.py`):**
   - *Đầu vào:* `data/raw/Mall_Customers.csv`.
   - *Xử lý:* Chuẩn hóa tên cột (`CustomerID`, `Gender`, `Age`, `Annual_Income_k$`, `Spending_Score`), kiểm định phạm vi logic, mã hóa `Gender_Code` (`Female = 0`, `Male = 1`), chuẩn hóa `StandardScaler` (`Mean = 0,0`, `Std = 1,0`) cho 3 không gian `2D (200, 2)`, `3D (200, 3)` và `4D (200, 4)`.
   - *Đầu ra:* `data/processed/clean_customers.csv` (`200` dòng × `6` cột), `outputs/stage_02.json`, `docs/report/02_feature_pipeline_report.html`.

3. **Chặng 3 — Huấn luyện và thử nghiệm tham số (`scripts/run_03_train.py`):**
   - *Đầu vào:* Ma trận đặc trưng đã chuẩn hóa (`2D` chính + `3D`, `4D` khảo sát).
   - *Xử lý:*
     - Khảo sát `2D / 3D / 4D` trên cả 3 thuật toán × 3 độ đo → xác nhận `2D` tốt nhất đồng loạt.
     - Quét `K = 2..10` cho `K-Means` (`n_init = 10`): `WCSS` giảm mạnh đến điểm khuỷu tay `K = 5` (`65,57`), đồng thời đạt `Silhouette = 0,5547` (cao nhất) và `DBI = 0,5722` (thấp nhất), `CH = 248,65`.
     - Thử nghiệm 3 phép liên kết cho `Hierarchical` (`K = 5`): `ward` (`Sil = 0,5538, DBI = 0,5779, CH = 244,41`) vượt `complete` (`0,5531`) và `average` (`0,4794`).
     - Quét 24 cấu hình lưới cho `DBSCAN` (giới hạn nhiễu $\le 25\%$): chọn `eps = 0,35, min_samples = 5` tách `6` cụm mật độ + `23` điểm nhiễu (`177/200` mẫu hợp lệ: `Sil = 0,5577, DBI = 0,5106, CH = 245,36`).
   - *Đầu ra:* `6` tệp tại `models/saved_models/`, `outputs/stage_03.json`, `docs/report/03_model_training_report.html`.

4. **Chặng 4 — Đánh giá và lập hồ sơ 5 phân khúc (`scripts/run_04_eval.py`):**
   - *Đầu vào:* 3 mô hình đã lưu, `metadata.json` và dữ liệu sạch.
   - *Xử lý:* Đối chiếu 3 độ đo nội tại → **K-Means Scratch (`K = 5`)** được chọn tự động làm mô hình tốt nhất trên đủ `200` khách hàng; tính động ngưỡng cắt Dendrogram `d ≈ 6,90`; vẽ 4 đồ thị `model_01..04.png` và chạy `build_persona_map()` lập hồ sơ 5 phân khúc:

| Cụm | Tên phân khúc (Persona) | Quy mô | Thu nhập TB | Chi tiêu TB | Tuổi TB | Tỷ lệ Nữ | Gợi ý chiến lược bán lẻ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Khách hàng Tiêu chuẩn (Standard)** | 81 (40,5%) | 55,3 k$ | 49,5 | 42,7 | 59,3% | Duy trì khuyến mãi định kỳ, thẻ thành viên và chăm sóc ổn định |
| **1** | **Cẩn trọng / Giữ tiền (Careful)** | 35 (17,5%) | 88,2 k$ | 17,1 | 41,1 | 45,7% | Nhấn mạnh chất lượng, độ bền, bảo hành dài hạn và hoàn tiền cao |
| **2** | **Tiêu xài Tự do (Spenders)** | 22 (11,0%) | 25,7 k$ | 79,4 | 25,3 | 59,1% | Sản phẩm theo xu hướng, flash sales, combo ưu đãi qua mạng xã hội |
| **3** | **Khách hàng VIP (Target)** | 39 (19,5%) | 86,5 k$ | 82,1 | 32,7 | 53,8% | Chăm sóc đặc quyền VIP, ưu tiên sản phẩm cao cấp và cá nhân hóa ưu đãi |
| **4** | **Khách hàng Tiết kiệm (Sensible)** | 23 (11,5%) | 26,3 k$ | 20,9 | 45,2 | 60,9% | Tập trung hàng thiết yếu giá hợp lý, gói tiết kiệm và tích điểm đổi quà |

   - *Đầu ra:* `docs/images/model_01..04.png`, `outputs/stage_04.json`, `docs/report/04_model_evaluation_report.html`, `index.html`, `run_log.html`.

5. **Chặng 5 — Demo phân loại khách hàng mới (`notebooks/demo.ipynb`):**
   - *Đầu vào:* Cặp thông số `(Thu nhập hàng năm k$, Điểm chi tiêu 1–100)` của khách hàng mới.
   - *Xử lý:* Nạp `preprocessor.joblib` và `best_model.joblib`, chuẩn hóa đầu vào, gán cụm gần nhất bằng `predict()`, gọi `build_persona_map()` để hiển thị Persona, chiến lược bán lẻ và chấm ngôi sao vị trí khách mới trên bản đồ 2D.
   - *Đầu ra:* Kết quả phân khúc và biểu đồ trực quan ngay trên sổ tay tương tác.
