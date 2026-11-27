# Decision Tree Regressor (Cây Quyết định Hồi quy — Scratch NumPy)

## 1. Mục tiêu
- Giải bài toán hồi quy phi tuyến phân đoạn bằng cách chia nhỏ không gian 12 đặc trưng thành các miền con có giá nhà gần giống nhau.
- Cài đặt thuần NumPy tại `models/algorithms/decision_tree.py` (`DecisionTreeRegressorScratch`, kế thừa `BaseEstimator, RegressorMixin`).

## 2. Đầu vào, đầu ra & 6 tham số khởi tạo (`__init__`)
- **Đầu vào:** Ma trận 12 đặc trưng $X \in \mathbb{R}^{N \times 12}$ và vector giá nhà $y \in \mathbb{R}^N$.
- **Đầu ra:** Giá trị trung bình các mẫu rơi vào nút lá đích (đơn vị `$1,000 USD`).
- **6 tham số khởi tạo khớp 1–1 với code:**
  - `max_depth` (mặc định `6`, sau dò `5`): độ sâu tối đa của cây giúp kiểm soát quá khớp.
  - `min_samples_split` (mặc định `10`, sau dò `5`): số mẫu tối thiểu tại một nút để tiếp tục tách nhánh.
  - `min_samples_leaf` (mặc định `5`, sau dò `5`): số mẫu tối thiểu phải có ở mỗi nhánh con sau khi tách.
  - `max_features` (mặc định `None`): số đặc trưng ứng viên xét tại mỗi nút (`None`, `"sqrt"`, `"log2"`, `float`, hoặc `int`).
  - `n_quantiles` (mặc định `20`): số mốc phân vị ứng viên (từ 5% đến 95%) dùng duyệt nhanh ngưỡng cắt trên mỗi cột.
  - `random_state` (mặc định `42`): hạt giống cố định khi chọn ngẫu nhiên tập con đặc trưng.

## 3. Tiêu chí tách nhánh
- Tìm cặp đặc trưng và ngưỡng $(j^*, t^*)$ tối đa hóa độ giảm tổng bình phương sai số SSE (tương đương giảm phương sai MSE):
  $$\Delta \text{SSE} = \left(\frac{(\sum_{i \in S_L} y_i)^2}{|S_L|} + \frac{(\sum_{i \in S_R} y_i)^2}{|S_R|}\right) - \frac{(\sum_{i \in S} y_i)^2}{|S|}$$

## 4. Nguyên lý hoạt động từng bước
1. **Kiểm tra điều kiện dừng:** Nếu chạm `max_depth`, số mẫu nhỏ hơn `min_samples_split`, hoặc mọi nhãn trong nút đã bằng nhau thì trả về nút lá mang giá trị trung bình $\bar{y}$.
2. **Duyệt ngưỡng phân vị:** Trên từng đặc trưng ứng viên, thử tối đa `n_quantiles` ngưỡng cắt hợp lệ (bảo đảm cả hai nhánh có ít nhất `min_samples_leaf` mẫu) và chọn nhát cắt có $\Delta \text{SSE}$ lớn nhất.
3. **Đệ quy & lưu độ quan trọng:** Cộng dồn $\Delta \text{SSE}$ vào `feature_importances_` (chuẩn hóa tổng về 1 sau khi xong cây), rồi xây tiếp nhánh trái ($x_j \le t^*$) và nhánh phải ($x_j > t^*$).
4. **Dự đoán:** Đưa từng mẫu mới đi từ gốc xuống lá theo chuỗi điều kiện so sánh ngưỡng để lấy giá trị tại lá.

## 5. Yêu cầu tiền xử lý
- Không nhạy cảm với thang đo, nhưng dùng chung dữ liệu đã chuẩn hóa `StandardScaler` để đồng bộ dây chuyền đối chuẩn với MLP PyTorch và Hồi quy tuyến tính.
