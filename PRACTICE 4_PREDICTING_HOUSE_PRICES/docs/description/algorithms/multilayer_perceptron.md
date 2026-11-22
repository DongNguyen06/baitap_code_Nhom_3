# Multilayer Perceptron Regressor (Mạng Nơ-ron Truyền thẳng Đa tầng)

### 1. Mục tiêu
* Giải quyết bài toán **hồi quy phi tuyến (Nonlinear Regression)**: Dự đoán giá trị nhà ở liên tục $y$ thông qua việc tự động học các biểu diễn đặc trưng phức tạp ở nhiều tầng trừu tượng khác nhau.
* Khắc phục triệt để hạn chế của các mô hình tuyến tính đơn giản nhờ định lý xấp xỉ vạn năng (*Universal Approximation Theorem*), cho phép mạng nơ-ron mô hình hóa được mọi hàm số liên tục bất kỳ với các hàm kích hoạt phi tuyến.

### 2. Input / Output & Tham số
* **Đầu vào (Input):** Vector đặc trưng 13 chiều sau chuẩn hóa $x = (x_1, x_2, \dots, x_{13}) \in \mathbb{R}^{13}$.
* **Đầu ra (Output):** Con số dự đoán giá nhà liên tục $\hat{y} \in \mathbb{R}$ (đơn vị: \$1,000 USD).
* **Kiến trúc mạng thực nghiệm:**
  * Lớp đầu vào: 13 nơ-ron (tương ứng 13 đặc trưng).
  * Lớp ẩn 1: 32 nơ-ron, hàm kích hoạt ReLU ($13 \times 32 + 32 = 448$ tham số).
  * Lớp ẩn 2: 16 nơ-ron, hàm kích hoạt ReLU ($32 \times 16 + 16 = 528$ tham số).
  * Lớp đầu ra: 1 nơ-ron, hàm kích hoạt Tuyến tính (Linear) ($16 \times 1 + 1 = 17$ tham số).
  * **Tổng tham số huấn luyện:** 993 tham số (weights & biases).

### 3. Evaluation Metrics / Criteria (Tiêu chí & Độ đo)
* **Hàm mất mát (Loss Function):** Tối thiểu hóa sai số toàn phương trung bình Mean Squared Error (MSE):
  $$J(W, b) = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2$$
* **Thuật toán tối ưu hóa (Optimizer):** `Adam` (Adaptive Moment Estimation) với tốc độ học thích ứng tự động, kết hợp ưu điểm của cả Momentum (bước nhảy quán tính) và RMSProp (điều chỉnh tốc độ học theo độ lớn gradient lịch sử).
* **Hệ thống 5 độ đo nghiệm thu:** $R^2$ Score, MSE, RMSE, MAE, MAPE (%).

### 4. How it works (Nguyên lý vận hành từng bước)

1. **Lan truyền tiến (Forward Propagation):**
   * *Tầng ẩn 1:* 
     $$Z^{[1]} = X W^{[1]} + b^{[1]}, \quad A^{[1]} = \text{ReLU}(Z^{[1]}) = \max(0, Z^{[1]})$$
   * *Tầng ẩn 2:* 
     $$Z^{[2]} = A^{[1]} W^{[2]} + b^{[2]}, \quad A^{[2]} = \text{ReLU}(Z^{[2]}) = \max(0, Z^{[2]})$$
   * *Tầng đầu ra:* 
     $$\hat{y} = Z^{[3]} = A^{[2]} W^{[3]} + b^{[3]}$$
     *(Lớp ra dùng hàm tuyến tính $f(z) = z$ để bảo toàn dải giá trị thực của bài toán hồi quy).*

2. **Tính toán tổn thất (Compute Loss):**
   * Đo lường chênh lệch giữa giá trị dự đoán $\hat{y}$ và giá trị thực tế $y$ trên từng mini-batch (kích thước batch = 32).

3. **Lan truyền ngược (Backpropagation):**
   * Áp dụng quy tắc dây chuyền giải tích (*Chain Rule*) để tính toán đạo hàm riêng của hàm mất mát theo từng ma trận trọng số và vector độ lệch:
     $$\frac{\partial J}{\partial W^{[l]}}, \quad \frac{\partial J}{\partial b^{[l]}} \quad (l = 1, 2, 3)$$

4. **Cập nhật trọng số với Adam (Parameter Update):**
   * Ước lượng moment bậc một $m_t$ và moment bậc hai $v_t$ của gradient có hiệu chỉnh độ lệch:
     $$W_{t+1} = W_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

5. **Lặp lại qua các Epochs:**
   * Huấn luyện liên tục qua 100 chu kỳ (Epochs), liên tục kiểm chứng sai số trên tập xác thực `validation_data` để giám sát khả năng tổng quát hóa.

### 5. Dữ liệu sử dụng & Yêu cầu tiền xử lý
* **Dạng dữ liệu:** Dữ liệu dạng bảng số (tabular numerical features).
* **Yêu cầu tiền xử lý bắt buộc:** Bắt buộc phải áp dụng `StandardScaler` (đưa dữ liệu về trung bình $\mu = 0$ và độ lệch chuẩn $\sigma = 1$). Nếu không chuẩn hóa, sự chênh lệch thứ nguyên giữa các biến sẽ làm bề mặt hàm mất mát bị kéo giãn cực độ, khiến quá trình tối ưu hóa Adam bị phân kỳ hoặc hội tụ rất chậm.
