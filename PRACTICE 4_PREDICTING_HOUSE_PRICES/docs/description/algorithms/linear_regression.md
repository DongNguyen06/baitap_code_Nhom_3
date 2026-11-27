# Linear Regression (Hồi quy Tuyến tính — Scratch NumPy)

## 1. Mục tiêu
- Giải bài toán hồi quy tuyến tính đa biến: dự đoán giá nhà `house_price_k_usd` bằng tổ hợp tuyến tính của 12 đặc trưng đầu vào đã chuẩn hóa.
- Đóng vai trò mô hình cơ sở (Baseline) tại `models/algorithms/linear_regression.py` (`LinearRegressionScratch`, kế thừa `BaseEstimator, RegressorMixin`) để kiểm chứng mức cải thiện của các mô hình phi tuyến.

## 2. Đầu vào, đầu ra & 1 tham số khởi tạo (`__init__`)
- **Đầu vào:** Ma trận đặc trưng 12 chiều đã chuẩn hóa ($X \in \mathbb{R}^{N \times 12}$).
- **Đầu ra:** Giá nhà dự đoán liên tục $\hat{y} = Xw + b$ (đơn vị `$1,000 USD`), trong đó $w \in \mathbb{R}^{12}$ là vector trọng số (`coef_`) và $b \in \mathbb{R}$ là hệ số chặn (`intercept_`).
- **Tham số khởi tạo khớp 1–1 với code:**
  - `l2` (mặc định `1e-4`): hệ số điều chuẩn Ridge $L_2$ giúp ma trận luôn khả nghịch và hạn chế quá khớp khi các đặc trưng còn tương quan với nhau (sau GridSearchCV chọn tối ưu `l2 = 10.0`).

## 3. Hàm mục tiêu tối ưu
- Tối thiểu hóa sai số bình phương trung bình kèm phạt Ridge $L_2$ (không phạt hệ số chặn $b$):
  $$J(\theta) = \|X_b \theta - y\|_2^2 + \lambda \|\theta_{1:}\|_2^2$$

## 4. Nguyên lý hoạt động từng bước
1. **Ghép cột hệ số chặn:** Thêm cột toàn số `1` vào đầu ma trận $X$ để tạo ma trận thiết kế $X_b = [\mathbf{1}, X] \in \mathbb{R}^{N \times 13}$.
2. **Tạo ma trận điều chuẩn:** Khởi tạo ma trận đường chéo $\lambda I'$ với phần tử góc trên trái bằng `0` để không phạt `intercept_`.
3. **Giải nghiệm đóng (Normal Equation):** Giải hệ tuyến tính $(X_b^T X_b + \lambda I') \theta = X_b^T y$ bằng `np.linalg.solve` (dự phòng `np.linalg.lstsq` nếu ma trận suy biến), tách $\theta_0$ làm `intercept_` và $\theta_{1:}$ làm `coef_`.
4. **Dự đoán:** Tính trực tiếp $\hat{y} = X \cdot w + b$ chỉ với một phép nhân ma trận.

## 5. Yêu cầu tiền xử lý
- Nên chuẩn hóa `StandardScaler` để các trọng số có cùng thang đo và điều chuẩn `l2` tác động công bằng lên cả 12 đặc trưng.
