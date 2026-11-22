# ĐẶC TẢ BÀI THỰC HÀNH 4: DỰ BÁO GIÁ NHÀ BẰNG MẠNG NƠ-RON MLP — NHÓM 3

## 1. Project Name
Dự báo Giá Nhà Boston bằng Mạng Nơ-ron Đa tầng Multilayer Perceptron (Multilayer Perceptron House Price Prediction — Practice 4).

## 2. Problem
Dự đoán giá trị trung vị của nhà ở có chủ sở hữu tại vùng ngoại ô Boston (`MEDV` — đơn vị: \$1,000 USD) dựa trên các thuộc tính kinh tế, xã hội, môi trường và đặc điểm kiến trúc.
- **Dữ liệu thực nghiệm:** `data/raw/boston_housing.csv` gồm 506 mẫu bất động sản chuẩn hóa, 13 đặc trưng đầu vào và 1 biến mục tiêu liên tục.
- **Phạm vi đồ án:** Tiền xử lý và chuẩn hóa đặc trưng chống rò rỉ dữ liệu (Data Leakage), thiết kế và huấn luyện mạng nơ-ron đa tầng MLP bằng `TensorFlow / Keras`, đối chuẩn toàn diện với 3 thuật toán hồi quy tự cài đặt từ đầu (Scratch) của Nhóm 3, xây dựng pipeline tự động hóa và hệ thống ghi nhật ký 5 tệp log độc lập.

## 3. Target User
- **Học thuật:** Giảng viên hướng dẫn (TS. Nguyễn Thị Khánh Tiên) và hội đồng bảo vệ bộ môn Học máy — Trường ĐH Giao thông Vận tải TP.HCM (UTH).
- **Ứng dụng thực tiễn:** Các chuyên viên định giá bất động sản, nhà đầu tư và cơ quan hoạch định chính sách cần công cụ dự báo giá nhà chính xác, bắt trọn cả mối quan hệ tuyến tính và phi tuyến phức tạp trong dữ liệu.

## 4. Input / Output
- **Đầu vào (Input — 13 Đặc trưng):**
  1. `CRIM`: Tỷ lệ tội phạm bình quân đầu người theo thị trấn.
  2. `ZN`: Tỷ lệ đất thổ cư được quy hoạch cho các lô đất trên 25.000 sq.ft.
  3. `INDUS`: Tỷ lệ diện tích kinh doanh phi bán lẻ trên mỗi thị trấn.
  4. `CHAS`: Biến giả vùng sông Charles (1 nếu giáp sông; 0 nếu không).
  5. `NOX`: Nồng độ oxit nitric (phần 10 triệu).
  6. `RM`: Số phòng trung bình trong một căn nhà.
  7. `AGE`: Tỷ lệ căn hộ có chủ sở hữu xây dựng trước năm 1940.
  8. `DIS`: Khoảng cách có trọng số đến 5 trung tâm việc làm tại Boston.
  9. `RAD`: Chỉ số khả năng tiếp cận các tuyến đường cao tốc hướng tâm.
  10. `TAX`: Mức thuế bất động sản toàn phần trên mỗi \$10,000.
  11. `PTRATIO`: Tỷ lệ học sinh trên giáo viên theo thị trấn.
  12. `B`: Chỉ số tỷ lệ dân cư gốc Phi được tính theo công thức phân vị.
  13. `LSTAT`: Tỷ lệ phần trăm dân số có vị thế kinh tế - xã hội thấp.
- **Đầu ra (Output):** Giá nhà dự đoán liên tục $\hat{y}$ (`MEDV` — tính theo đơn vị \$1,000 USD).

## 5. Core Features
- **Khám phá dữ liệu (EDA):** Kiểm tra chất lượng dữ liệu sạch (0 giá trị khuyết), phân tích tương quan Pearson định lượng (chỉ ra `RM` tương quan dương mạnh nhất $+0.70$ và `LSTAT` tương quan âm mạnh nhất $-0.74$), trực quan hóa phân phối giá nhà.
- **Tiền xử lý & Khử rò rỉ (Feature Scaling):** Áp dụng `StandardScaler` (chỉ học tham số trên tập Train và transform đồng nhất trên Test), bảo toàn tính khách quan của dữ liệu đánh giá.
- **Thiết kế mạng MLP (Keras):** Kiến trúc truyền thẳng gồm 2 lớp ẩn `Dense(32, ReLU) -> Dense(16, ReLU)` và 1 lớp đầu ra tuyến tính `Dense(1, Linear)`, tối ưu hóa bằng thuật toán `Adam` và hàm mất mát `MSE`.
- **Giám sát học tập (Learning Curves):** Theo dõi diễn biến của `loss`, `val_loss`, `mae`, `val_mae` qua 100 Epochs để phân tích độ hội tụ và kiểm soát Overfitting.
- **Đối chuẩn mô hình Scratch:** Kết nối trực tiếp 3 thuật toán hồi quy Scratch thuần NumPy của Nhóm 3 từ Practice 2:
  1. *Linear Regression Scratch (Normal Equation)*.
  2. *Decision Tree Regressor Scratch (Variance Reduction / MSE)*.
  3. *Random Forest Regressor Scratch (Bagging & Feature Subspace)*.
- **Tự động hóa & Logging chuẩn công nghiệp:** Điều phối qua script `run_pipeline.py`, xuất đầy đủ 5 tệp nhật ký độc lập trong `logs/` và xuất báo cáo standalone `PRACTICE_4_REPORT.html`.

## 6. Technology Constraints
- **Môi trường:** Python 3.10+, TensorFlow 2.10.1, Protobuf 3.19.6, Scikit-learn 1.7.1, Pandas 2.3.3, NumPy 1.26.4, Matplotlib 3.10.9.
- **Tổ chức mã nguồn:** Chuẩn 7 thư mục monorepo đồng bộ với Practice 1, 2, 3 (`data/`, `docs/`, `logs/`, `models/`, `notebooks/`, `outputs/`, `scripts/`).

## 7. Algorithm / Evaluation
- **Phân chia dữ liệu:** Tách độc lập 80% Train (404 mẫu) và 20% Test (102 mẫu) cố định hạt giống ngẫu nhiên `random_state = 42`.
- **Hệ thống 5 độ đo nghiệm thu:**
  1. $R^2$ Score (Hệ số xác định phương sai).
  2. MSE (Mean Squared Error — Mất mát toàn phương trung bình).
  3. RMSE (Root Mean Squared Error — Độ lệch chuẩn sai số theo \$1,000s).
  4. MAE (Mean Absolute Error — Sai số tuyệt đối trung bình theo \$1,000s).
  5. MAPE (%) (Mean Absolute Percentage Error — Phần trăm sai số tuyệt đối).
- **Kết quả nghiệm thu:** Mô hình Deep Learning MLP đạt $R^2 = 0.8317$, $\text{MAPE} = 12.91\%$, giải thích vượt trội hơn hẳn Hồi quy tuyến tính ($R^2 = 0.6688$) và cạnh tranh trực tiếp với Rừng ngẫu nhiên Scratch ($R^2 = 0.8149$).
