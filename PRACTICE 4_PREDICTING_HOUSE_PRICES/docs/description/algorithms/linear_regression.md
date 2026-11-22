# Linear Regression (Hồi quy Tuyến tính Cổ điển — Scratch Nhóm 3)

### 1. Mục tiêu
* Giải quyết bài toán **hồi quy tuyến tính đa biến (Multiple Linear Regression)**: Dự đoán giá nhà liên tục $y \in \mathbb{R}$ thông qua tổ hợp tuyến tính của 13 đặc trưng đầu vào.
* Đóng vai trò là mô hình cơ sở (Baseline) chuẩn mực để định lượng mức độ cải thiện của mạng nơ-ron đa tầng (MLP) và các mô hình phi tuyến dựa trên cây.

### 2. Input / Output & Tham số
* **Đầu vào (Input):** Vector đặc trưng 13 chiều đã chuẩn hóa $x = (x_1, x_2, \dots, x_{13}) \in \mathbb{R}^{13}$.
* **Đầu ra (Output):** Giá trị dự đoán liên tục:
  $$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_{13} x_{13} + b = x^T w + b$$
* **Tham số mô hình học:** Vector trọng số $w \in \mathbb{R}^{13}$ và hệ số chặn (intercept / bias) $b \in \mathbb{R}$.

### 3. Evaluation Metrics / Criteria (Tiêu chí & Độ đo)
* **Hàm mục tiêu tối ưu (Objective Function):** Tối thiểu hóa tổng bình phương sai số có điều chuẩn Ridge $L_2$ ổn định số học:
  $$J(\theta) = \frac{1}{N} \|X_b \theta - y\|_2^2 + \lambda \|\theta_{1:}\|^2_2$$
* **Bộ 5 độ đo đánh giá:** $R^2$ Score, MSE, RMSE, MAE, MAPE (%).

### 4. How it works (Nguyên lý vận hành từng bước)

1. **Mở rộng ma trận thiết kế (Bias Augmentation):**
   * Ghép thêm cột toàn số $1$ vào đầu ma trận đặc trưng $X \in \mathbb{R}^{N \times 13}$ để tạo ma trận thiết kế $X_b = [\mathbf{1}, X] \in \mathbb{R}^{N \times 14}$.
2. **Giải nghiệm đóng (Closed-form Normal Equation) hoặc Hạ độ dốc (Gradient Descent):**
   * *Phương pháp Nghiệm đóng (Normal Equation với điều chuẩn $L_2$):* Tính trực tiếp vector tham số tối ưu toàn cục trong một bước đại số tuyến tính:
     $$\theta^* = (X_b^T X_b + \lambda I')^{-1} X_b^T y$$
     *(trong đó $I'$ là ma trận đơn vị có phần tử đầu tiên $I'_{0,0} = 0$ để không phạt hệ số chặn $b$).*
   * *Phương pháp Gradient Descent:* Cập nhật lặp $\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta)$.
3. **Suy luận (Prediction):**
   * Với bất động sản mới $x_{\text{new}}$, giá nhà dự đoán được tính tức thời qua phép nhân vô hướng: $\hat{y} = x_{\text{new}}^T w + b$.

### 5. Dữ liệu sử dụng & Yêu cầu tiền xử lý
* **Dạng dữ liệu:** Dữ liệu dạng bảng số liên tục (tabular numerical features).
* **Yêu cầu tiền xử lý:** Cần chuẩn hóa đặc trưng bằng `StandardScaler` để các trọng số $w_j$ phản ánh trực tiếp tầm quan trọng tương đối của từng thuộc tính đối với giá nhà Boston.
