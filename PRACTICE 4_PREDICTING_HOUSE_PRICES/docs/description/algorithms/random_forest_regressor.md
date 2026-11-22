# Random Forest Regressor (Rừng Ngẫu nhiên Hồi quy — Scratch Nhóm 3)

### 1. Mục tiêu
* Giải quyết bài toán **hồi quy kết hợp (Ensemble Regression)**: Xây dựng một tập hợp nhiều cây quyết định hồi quy độc lập để giảm thiểu triệt để phương sai (Variance Reduction) và triệt tiêu nguy cơ quá khớp (Overfitting) vốn có của cây quyết định đơn lẻ.
* Đạt vị trí Quán quân hoặc Á quân về độ chính xác dự báo trên dữ liệu dạng bảng quy mô vừa và nhỏ nhờ nguyên lý *"Trí tuệ tập thể"* (Wisdom of the Crowd).

### 2. Input / Output & Tham số
* **Đầu vào (Input):** Bảng dữ liệu chứa $N$ vector đặc trưng 13 chiều và giá trị mục tiêu liên tục $y \in \mathbb{R}$.
* **Đầu ra (Output):** Giá trị dự đoán trung bình từ toàn bộ quần thể cây:
  $$\hat{y} = \frac{1}{B} \sum_{b=1}^B \hat{y}_b(x)$$
* **Tham số mô hình học:**
  * `n_estimators`: Số lượng cây quyết định trong rừng (thực nghiệm: 50 cây).
  * `max_depth`: Độ sâu tối đa của mỗi cây (thực nghiệm: 6 tầng).
  * `random_state`: Hạt giống ngẫu nhiên cố định để tái lập kết quả (42).

### 3. Evaluation Metrics / Criteria (Tiêu chí & Độ đo)
* **Tiêu chuẩn tách nhánh:** Giảm thiểu phương sai sai số Mean Squared Error (MSE) tại mỗi nút phân chia:
  $$\Delta \text{MSE} = \text{MSE}_{\text{parent}} - \left( \frac{N_{\text{left}}}{N} \text{MSE}_{\text{left}} + \frac{N_{\text{right}}}{N} \text{MSE}_{\text{right}} \right)$$
* **Bộ 5 độ đo đánh giá:** $R^2$ Score, MSE, RMSE, MAE, MAPE (%).

### 4. How it works (Nguyên lý vận hành từng bước)

1. **Lấy mẫu có hoàn lại (Bootstrap Aggregation / Bagging):**
   * Với mỗi cây thứ $b \in \{1, \dots, B\}$, thuật toán rút trích ngẫu nhiên một tập con gồm $N$ mẫu từ tập huấn luyện gốc có lặp lại. Xấp xỉ $63.2\%$ mẫu sẽ xuất hiện trong tập con, còn lại $36.8\%$ là mẫu ngoài túi (Out-Of-Bag — OOB).

2. **Chọn ngẫu nhiên tập con đặc trưng (Random Subspace):**
   * Tại mỗi nút phân nhánh của từng cây, thuật toán chỉ xem xét ngẫu nhiên $k = \sqrt{D}$ hoặc $k = D/3$ đặc trưng trong số 13 đặc trưng. Cơ chế này giúp giải tương quan giữa các cây, ngăn ngừa một đặc trưng quá mạnh thống trị toàn bộ cấu trúc rừng.

3. **Xây dựng cây quyết định độc lập:**
   * Mỗi cây được phát triển độc lập cho đến khi chạm giới hạn `max_depth = 6` hoặc khi số mẫu tại nút lá quá nhỏ.

4. **Tổng hợp kết quả (Averaging / Ensemble):**
   * Khi dự đoán một mẫu nhà mới $x$, mẫu này được đưa qua đồng thời toàn bộ 50 cây. Giá trị dự đoán cuối cùng là trung bình số học kết quả của tất cả các cây thành viên:
     $$\hat{y}(x) = \frac{1}{B} \sum_{b=1}^B T_b(x)$$

### 5. Dữ liệu sử dụng & Yêu cầu tiền xử lý
* **Dạng dữ liệu:** Cực kỳ phù hợp với dữ liệu dạng bảng số và phân loại hỗn hợp.
* **Đặc tính tiền xử lý:** Không nhạy cảm với thang đo của đặc trưng (không bắt buộc chuẩn hóa), có khả năng kháng ngoại lai xuất sắc và tự động nắm bắt quan hệ tương tác bậc cao giữa các biến.
