# Decision Tree Regressor (Cây Quyết định Hồi quy — Scratch Nhóm 3)

### 1. Mục tiêu
* Giải quyết bài toán **hồi quy phi tuyến phân đoạn (Piecewise Non-linear Regression)**: Dự đoán giá trị nhà ở liên tục $y$ bằng cách phân hoạch đệ quy không gian 13 đặc trưng thành các miền con đồng nhất.
* Tự động phát hiện ngưỡng cắt tối ưu trên từng thuộc tính (như số phòng `RM`, tỷ lệ cư dân thu nhập thấp `LSTAT`) mà không yêu cầu giả định quan hệ tuyến tính giữa đầu vào và đầu ra.

### 2. Input / Output & Tham số
* **Đầu vào (Input):** Ma trận đặc trưng $X \in \mathbb{R}^{N \times 13}$ và vector giá nhà thực tế $y \in \mathbb{R}^N$.
* **Đầu ra (Output):** Giá trị dự đoán tại nút lá bằng trung bình cộng các mẫu huấn luyện rơi vào nút lá đó:
  $$\hat{y}_{\text{leaf}} = \frac{1}{|S_{\text{leaf}}|} \sum_{i \in S_{\text{leaf}}} y_i$$
* **Tham số mô hình học:**
  * `max_depth`: Độ sâu tối đa của cây (thực nghiệm: 5 tầng) nhằm kiểm soát quá khớp.
  * `min_samples_split`: Số mẫu tối thiểu để tiếp tục tách nút.
  * `min_samples_leaf`: Số mẫu tối thiểu tại mỗi nút lá.

### 3. Evaluation Metrics / Criteria (Tiêu chí & Độ đo)
* **Tiêu chí tách nhánh (Splitting Criterion):** Tối đa hóa độ giảm phương sai (Variance / MSE Reduction) tại mỗi nút cha $S$ khi tách thành 2 nút con $S_L$ và $S_R$:
  $$\Delta \text{MSE}(j, t) = \text{MSE}(S) - \left( \frac{|S_L|}{|S|} \text{MSE}(S_L) + \frac{|S_R|}{|S|} \text{MSE}(S_R) \right)$$
  trong đó $\text{MSE}(S) = \frac{1}{|S|} \sum_{i \in S} (y_i - \bar{y}_S)^2$.
* **Bộ 5 độ đo đánh giá:** $R^2$ Score, MSE, RMSE, MAE, MAPE (%).

### 4. How it works (Nguyên lý vận hành từng bước)

1. **Khởi tạo nút gốc (Root Node):** Bắt đầu với toàn bộ tập dữ liệu huấn luyện tại nút gốc và tính phương sai ban đầu $\text{MSE}(S)$.
2. **Duyệt tìm nhát cắt tối ưu (Greedy Quantile Split Search):**
   * Duyệt qua từng đặc trưng $j \in \{1, \dots, 13\}$ và các ngưỡng phân vị ứng viên $t$.
   * Chia mẫu thành nhánh trái $S_L = \{i \mid x_{i,j} \le t\}$ và nhánh phải $S_R = \{i \mid x_{i,j} > t\}$.
   * Chọn cặp $(j^*, t^*)$ mang lại độ giảm phương sai $\Delta \text{MSE}$ lớn nhất.
3. **Đệ quy phát triển cây (Recursive Partitioning):** Lặp lại quá trình tách cho $S_L$ và $S_R$ cho đến khi đạt `max_depth`, số mẫu nhỏ hơn `min_samples_split`, hoặc phương sai bằng 0.
4. **Suy luận (Inference):** Đưa mẫu nhà mới đi từ gốc xuống lá theo chuỗi điều kiện $x_j \le t$, trả về giá trị trung bình lưu tại nút lá đích.

### 5. Dữ liệu sử dụng & Yêu cầu tiền xử lý
* **Dạng dữ liệu:** Dữ liệu dạng bảng số và phân loại (tabular data).
* **Đặc tính tiền xử lý:** Bất biến với phép biến đổi đơn điệu của đặc trưng (không bắt buộc chuẩn hóa, nhưng dùng chung tập `X_train_scaled` giúp đồng nhất pipeline đối chuẩn với MLP và Linear Regression).
