# MÔ TẢ DỰ ÁN — BÀI THỰC HÀNH 4: DỰ BÁO GIÁ NHÀ BOSTON (NHÓM 3)

## 1. Tên dự án
Dự báo giá nhà ở ngoại ô thành phố Boston bằng Mạng Nơ-ron Đa tầng (Multilayer Perceptron — PyTorch) và đối chiếu với 3 thuật toán hồi quy tự viết.

## 2. Bài toán đặt ra
Cho bảng thông tin về đặc điểm nhà ở, kinh tế – xã hội, môi trường, thuế và vị trí của các khu vực dân cư tại Boston, dự đoán trước mức giá nhà trung vị của khu vực đó. Kết quả giúp người mua, chuyên viên định giá và nhà đầu tư ước lượng nhanh mức giá hợp lý và nắm rõ yếu tố nào tác động mạnh nhất đến giá bất động sản.

## 3. Bộ dữ liệu sử dụng
- **Nguồn tệp:** `data/raw/boston_housing.csv` (bộ dữ liệu Boston Housing gốc năm 1978, lưu bản offline vì `scikit-learn >= 1.2` đã gỡ hàm `load_boston()`).
- **Quy mô ban đầu:** 506 khu vực dân cư với 14 cột (13 đặc trưng viết tắt + 1 cột giá nhà `MEDV`), không có ô trống và không trùng lặp, nhưng có 16 khu vực bị cắt trần ở mốc `50.0` và cặp cột `RAD–TAX` trùng thông tin mạnh (`r = +0.91`).
- **Quy mô sau làm sạch:** 490 khu vực hợp lệ với **12 đặc trưng đầu vào** và **1 biến mục tiêu**, toàn bộ đã đổi sang tên tiếng Anh dễ đọc kèm bảng chú thích tiếng Việt.

## 4. Đầu vào và đầu ra của hệ thống
- **Đầu vào (12 đặc trưng của một khu vực):** `crime_rate` (tỷ lệ tội phạm), `large_lot_zone_pct` (% đất lô lớn), `industrial_area_pct` (% đất công nghiệp), `charles_river_border` (giáp sông Charles), `air_pollution_nox` (ô nhiễm NOx), `avg_rooms` (số phòng trung bình), `old_houses_pct` (% nhà cũ trước 1940), `distance_to_jobs` (khoảng cách tới 5 trung tâm việc làm), `property_tax_rate` (thuế nhà đất), `pupil_teacher_ratio` (tỷ lệ học sinh/giáo viên), `black_pop_index` (chỉ số nhân khẩu học gốc) và `low_income_pct` (% dân cư thu nhập thấp).
- **Đầu ra:** Giá nhà trung vị dự đoán `house_price_k_usd` tính theo đơn vị **\$1,000 USD**.

## 5. Đối tượng sử dụng
- **Trong môn học:** Giảng viên (TS. Nguyễn Thị Khánh Tiên) và sinh viên môn Học máy, đánh giá khả năng xây dựng mạng nơ-ron bằng **PyTorch** kết hợp đối chuẩn với 3 thuật toán hồi quy tự cài đặt bằng NumPy.
- **Hướng ứng dụng thực tế:** Chuyên viên định giá và người mua nhà cần công cụ tham khảo giá nhanh theo từng kịch bản khu vực.

## 6. Phạm vi thực hiện và tiêu chí đánh giá
- **Phạm vi thực hiện:** Khám phá dữ liệu gốc (Read-Only), làm sạch (lọc 16 mẫu chạm trần `$50k`, loại cột `RAD`, đổi tên dễ đọc), chuẩn hóa `StandardScaler` chống rò rỉ dữ liệu, cài đặt mạng MLP bằng **PyTorch** và 3 thuật toán hồi quy tự viết (Hồi quy tuyến tính, Cây quyết định, Rừng ngẫu nhiên) trong `models/algorithms/`, kiểm định chéo 5 lượt, dò siêu tham số tối ưu, đánh giá độc lập trên tập Test và xây dựng sổ tay dự báo thử (`notebooks/demo.ipynb`).
- **Không thực hiện trong bài lab:** Không dùng thư viện Keras/TensorFlow và không dùng kiến trúc CNN/RNN vốn dành cho ảnh hoặc chuỗi.
- **Tiêu chí đánh giá:** Kiểm tra trên tập Test độc lập (20% dữ liệu, 98 khu vực) bằng đủ **5 độ đo hồi quy** theo đơn vị thực `$1,000 USD`: Hệ số xác định ($R^2$), sai số chuẩn (RMSE), sai số tuyệt đối trung bình (MAE), bình phương sai số trung bình (MSE) và sai số phần trăm trung bình (MAPE).
