# Hồi Quy Tuyến Tính (Linear Regression)

*(Mã nguồn tự cài đặt: `models/algorithms/linear_regression.py`)*

## 1. Thuật toán này làm gì?
Dự đoán một con số liên tục (doanh số đơn hàng) bằng cách gán cho mỗi đặc trưng đầu vào một **trọng số** rồi cộng dồn lại thành một công thức tuyến tính:

$$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b$$

Trong bài thực hành, đây là **mô hình cơ sở (mốc so sánh)** vì cấu trúc đơn giản, tính toán rất nhanh và dễ kiểm tra trực tiếp.

## 2. Đầu vào và đầu ra
- **Đầu vào:** Ma trận đặc trưng dạng số $X$ (42 cột sau khi chuẩn hóa biến số và mã hóa cột chữ) cùng giá trị mục tiêu $y = \log(1 + \text{Amount})$.
- **Mô hình học được:** Bộ trọng số `coef_` ($w$) cho từng cột và hệ số chặn `intercept_` ($b$).
- **Đầu ra:** Con số dự đoán $\hat{y}$ ở thang log (sau đó đổi ngược `expm1` về tiền thật INR).

## 3. Cách hoạt động trong code
1. **Thêm cột hệ số chặn:** Khi `fit_intercept = True`, ghép thêm một cột toàn số `1` vào đầu bảng $X$ để học mức giá nền $b$.
2. **Cộng phạt ổn định L2 (Ridge):** Cộng một lượng nhỏ $\lambda$ (`l2`) vào đường chéo ma trận (không phạt hệ số chặn $b$) để phép tính luôn giải được, tránh lỗi khi có các cột tương quan nhau.
3. **Tính thẳng bộ trọng số tối ưu:** Giải trực tiếp hệ phương trình nghiệm đóng:
   $$(X_b^T X_b + \lambda I)\,\theta = X_b^T y$$
4. **Dự đoán đơn mới:** Lấy bảng đặc trưng mới nhân với bộ trọng số `coef_` rồi cộng thêm `intercept_`.

## 4. Các tham số chính trong code (`__init__`)
- `l2` *(mặc định `1e-4`, tối ưu qua GridSearchCV: `0.001`)*: hệ số phạt giúp trọng số ổn định và tránh suy biến ma trận.
- `fit_intercept` *(giữ cố định `True`)*: luôn học giá trị nền $b$ để trọng số của từng cột phản ánh đúng mức ảnh hưởng thật.

## 5. Tiêu chí học, độ đo đánh giá và đặc điểm dữ liệu
- **Tiêu chí lúc học:** Tìm bộ trọng số sao cho tổng bình phương sai số (MSE) trên tập huấn luyện nhỏ nhất.
- **5 độ đo đánh giá trên tập kiểm tra (INR):** $R^2$, RMSE, MAE, MSE, MAPE (đạt $R^2 = 0,4898$, RMSE = `195,83 INR`, MAE = `139,82 INR`, MAPE = `20,79%`).
- **Lưu ý dữ liệu:** Cần chuẩn hóa biến số, lọc bớt cột trùng thông tin (`is_weekend`) và đổi số lượng sang `log_qty` để quan hệ với `log(Amount)` thành đường thẳng.
