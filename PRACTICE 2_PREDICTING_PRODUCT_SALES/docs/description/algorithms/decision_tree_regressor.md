# Cây Quyết Định Hồi Quy (Decision Tree Regressor)

*(Mã nguồn tự cài đặt: `models/algorithms/decision_tree.py`)*

## 1. Thuật toán này làm gì?
Chia nhỏ tập đơn hàng thành nhiều nhóm con dần đều bằng chuỗi **câu hỏi điều kiện Đúng/Sai** (ví dụ: *"có phải ngành hàng kurta không?"*, *"số lượng mua có lớn hơn mức ngưỡng không?"*). Khi một đơn hàng rơi vào một **nút lá** ở cuối cây, kết quả dự đoán chính là **trung bình cộng doanh số** của các đơn huấn luyện nằm trong lá đó.

## 2. Đầu vào và đầu ra
- **Đầu vào:** Ma trận đặc trưng dạng số $X$ (42 cột) và giá trị mục tiêu $y = \log(1 + \text{Amount})$.
- **Mô hình học được:** Cấu trúc cây gồm các nút rẽ nhánh (`TreeNode`: tên cột chia, ngưỡng chia, nhánh trái/phải) và giá trị trung bình tại từng nút lá, kèm độ quan trọng của từng đặc trưng (`feature_importances_`).
- **Đầu ra:** Con số dự đoán $\hat{y}$ ở thang log (đổi ngược `expm1` về tiền thật INR).

## 3. Cách hoạt động trong code
1. **Bắt đầu từ nút gốc:** Gom toàn bộ mẫu huấn luyện vào nút đầu tiên (độ sâu = `0`).
2. **Tìm nhát cắt tốt nhất bằng mốc phân vị (Quantile):** Với mỗi cột đặc trưng, nếu cột có ít giá trị (như cột 0/1) thì thử trực tiếp các giá trị sẵn có; nếu cột có nhiều giá trị liên tục thì chọn tối đa `n_quantiles` mốc phân vị từ 5% đến 95% để tìm ngưỡng nhanh mà vẫn bám sát phân bố.
3. **Chọn nhát cắt giảm sai số bình phương (MSE) nhiều nhất:** Thử tách sang nhánh trái ($\le$ ngưỡng) và nhánh phải ($>$ ngưỡng), chọn cặp `(cột, ngưỡng)` làm tổng sai số bình phương hai nhánh con nhỏ nhất.
4. **Dừng tách nhánh:** Biến thành nút lá khi chạm độ sâu tối đa (`max_depth`), số mẫu ít hơn `min_samples_split`, không còn nhát cắt nào giữ đủ `min_samples_leaf` mẫu ở mỗi bên, hoặc các giá trị $y$ trong nút đã giống hệt nhau.
5. **Dự đoán đơn mới:** Cho đơn đi từ gốc theo các điều kiện trái/phải cho đến khi chạm nút lá và lấy giá trị trung bình của lá đó.

## 4. Các tham số chính trong code (`__init__`)
- `max_depth` *(tối ưu qua GridSearchCV: `8`)*: độ sâu tối đa của cây, càng sâu cây càng chi tiết nhưng dễ học vẹt.
- `min_samples_split` *(tối ưu: `5`)*: số mẫu tối thiểu một nút phải có mới được tách tiếp.
- `min_samples_leaf` *(tối ưu: `5`)*: số mẫu ít nhất phải nằm lại ở mỗi nút lá sau khi tách.
- `max_features` *(để `None` với cây đơn)*: số đặc trưng xét ngẫu nhiên ở mỗi nút (dùng khi ghép nhiều cây trong Rừng ngẫu nhiên).
- `n_quantiles` *(mặc định `20`)*: số mốc phân vị ứng viên để tìm ngưỡng chia nhanh.
- `random_state` *(cố định `42`)*: hạt giống ngẫu nhiên giúp chạy lại ra đúng cùng kết quả.

## 5. Tiêu chí học, độ đo đánh giá và đặc điểm dữ liệu
- **Tiêu chí tách nhánh:** Giảm sai số bình phương trung bình (MSE) tại hai nhánh con nhiều nhất.
- **5 độ đo đánh giá trên tập kiểm tra (INR):** $R^2$, RMSE, MAE, MSE, MAPE (đạt $R^2 = 0,4890$, RMSE = `195,99 INR`, MAE = `139,54 INR`, MAPE = `20,71%`).
- **Ưu/nhược điểm:** Học được quan hệ phi tuyến tính và dễ giải thích đường đi, nhưng một cây đơn dễ biến động nếu dữ liệu thay đổi nhẹ.
