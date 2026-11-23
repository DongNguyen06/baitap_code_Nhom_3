# Rừng Ngẫu Nhiên Hồi Quy (Random Forest Regressor)

*(Mã nguồn tự cài đặt: `models/algorithms/random_forest.py`)*

## 1. Thuật toán này làm gì?
Thay vì chỉ tin vào một cây quyết định đơn lẻ (dễ lệch và dễ học vẹt), Rừng ngẫu nhiên xây dựng **nhiều cây quyết định độc lập** từ các góc nhìn khác nhau của dữ liệu, rồi **lấy trung bình cộng dự đoán của tất cả các cây** để cho ra kết quả cuối cùng ổn định và chính xác hơn.

## 2. Đầu vào và đầu ra
- **Đầu vào:** Ma trận đặc trưng dạng số $X$ (42 cột) và giá trị mục tiêu $y = \log(1 + \text{Amount})$.
- **Mô hình học được:** Danh sách `n_estimators` cây quyết định độc lập (`trees_`) và bảng xếp hạng mức độ đóng góp trung bình của từng đặc trưng (`feature_importances_`).
- **Đầu ra:** Giá trị trung bình cộng dự đoán của toàn bộ các cây trong rừng:
  $$\hat{y} = \frac{1}{B} \sum_{b=1}^{B} T_b(x)$$
  *(sau đó đổi ngược `expm1` về tiền thật INR).*

## 3. Cách hoạt động trong code
1. **Bốc mẫu lặp lại cho từng cây (Bootstrap):** Với mỗi cây, bốc ngẫu nhiên có hoàn lại đúng $N$ mẫu từ tập huấn luyện để mỗi cây học trên một phiên bản dữ liệu hơi khác nhau.
2. **Chọn ngẫu nhiên nhóm đặc trưng ở mỗi nút (Random Subspace):** Khi mỗi cây tìm nhát cắt tại một nút, nó chỉ xét một tỷ lệ cột được chọn ngẫu nhiên (`max_features`) thay vì mọi cột — nhờ vậy các cây trong rừng đa dạng, không mọc giống hệt nhau.
3. **Huấn luyện từng cây độc lập:** Gọi lại lớp `DecisionTreeRegressorScratch` với hạt giống riêng (`tree_seed`) cho từng cây và cộng dồn độ quan trọng đặc trưng.
4. **Tổng hợp kết quả:** Khi dự đoán đơn hàng mới, cho đơn chạy qua toàn bộ các cây rồi lấy trung bình cộng.

## 4. Các tham số chính trong code (`__init__`)
- `n_estimators` *(tối ưu qua GridSearchCV: `25`)*: số lượng cây quyết định trong rừng.
- `max_depth` *(tối ưu: `8`)*: độ sâu tối đa của từng cây.
- `max_features` *(tối ưu: `0.7`)*: tỷ lệ/số lượng đặc trưng được chọn ngẫu nhiên ở mỗi nút chia.
- `min_samples_split` *(tối ưu: `10`)*: số mẫu ít nhất để tách tiếp một nút.
- `min_samples_leaf` *(tối ưu: `3`)*: số mẫu ít nhất tại mỗi nút lá.
- `bootstrap` *(cố định `True`)*: bật cơ chế bốc mẫu có hoàn lại cho từng cây.
- `n_quantiles` *(mặc định `15`)*: số mốc phân vị ứng viên của mỗi cây để tăng tốc tìm ngưỡng.
- `random_state` *(cố định `42`)*: hạt giống ngẫu nhiên để cố định kết quả giữa các lần chạy.

## 5. Tiêu chí học, độ đo đánh giá và đặc điểm dữ liệu
- **Tiêu chí học:** Mỗi cây tối ưu giảm MSE trên tập mẫu con của riêng nó; việc lấy trung bình nhiều cây đa dạng giúp giảm phương sai sai số tổng thể.
- **5 độ đo đánh giá trên tập kiểm tra (INR):** $R^2$, RMSE, MAE, MSE, MAPE — **đạt kết quả tốt nhất trên cả 5 độ đo** ($R^2 = 0,4906$, RMSE = `195,68 INR`, MAE = `139,17 INR`, MSE = `38.290,04`, MAPE = `20,66%`, tốc độ `0,095 ms/đơn`).
- **Giải thích đặc trưng:** Tự tính được Top 15 đặc trưng ảnh hưởng mạnh nhất, dẫn đầu là `Category_kurta`, `Category_Set`, `Category_Top`, `Category_Western Dress` và `log_qty`.
