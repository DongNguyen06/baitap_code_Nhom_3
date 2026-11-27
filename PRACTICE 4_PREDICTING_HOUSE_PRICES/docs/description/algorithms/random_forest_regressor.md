# Random Forest Regressor (Rừng Ngẫu nhiên Hồi quy — Scratch NumPy)

## 1. Mục tiêu
- Kết hợp nhiều cây quyết định hồi quy độc lập (Ensemble) để giảm mạnh phương sai và hạn chế quá khớp so với một cây đơn lẻ.
- Cài đặt thuần NumPy tại `models/algorithms/random_forest.py` (`RandomForestRegressorScratch`, kế thừa `BaseEstimator, RegressorMixin`).

## 2. Đầu vào, đầu ra & 8 tham số khởi tạo (`__init__`)
- **Đầu vào:** Ma trận 12 đặc trưng $X \in \mathbb{R}^{N \times 12}$ và vector giá nhà $y \in \mathbb{R}^N$.
- **Đầu ra:** Trung bình cộng dự đoán của toàn bộ các cây trong rừng $\hat{y} = \frac{1}{B} \sum_{b=1}^{B} T_b(x)$ (đơn vị `$1,000 USD`).
- **8 tham số khởi tạo khớp 1–1 với code:**
  - `n_estimators` (mặc định `50`, sau dò `50`): số lượng cây quyết định trong rừng.
  - `max_depth` (mặc định `6`, sau dò `8`): độ sâu tối đa của mỗi cây thành viên.
  - `min_samples_split` (mặc định `10`): số mẫu tối thiểu để tách nút trong từng cây.
  - `min_samples_leaf` (mặc định `5`, sau dò `2`): số mẫu tối thiểu tại mỗi nút lá.
  - `max_features` (mặc định `"sqrt"`, sau dò `0.7`): tỷ lệ / số đặc trưng xét ngẫu nhiên tại mỗi nút tách nhánh.
  - `bootstrap` (mặc định `True`): có lấy mẫu có hoàn lại (Bagging) cho từng cây hay không.
  - `n_quantiles` (mặc định `15`): số mốc phân vị ứng viên mỗi cây dùng khi tìm ngưỡng cắt.
  - `random_state` (mặc định `42`): hạt giống gốc sinh hạt giống riêng cho từng cây để tái lập kết quả.

## 3. Tiêu chí tách nhánh & Độ quan trọng đặc trưng
- Mỗi cây thành viên dùng `DecisionTreeRegressorScratch` tối ưu độ giảm tổng bình phương sai số $\Delta \text{SSE}$.
- `feature_importances_` của rừng là trung bình chuẩn hóa độ quan trọng đặc trưng của toàn bộ các cây (nhờ đó trích xuất được Top 12 yếu tố ảnh hưởng đến giá nhà ở Chặng 4).

## 4. Nguyên lý hoạt động từng bước
1. **Lấy mẫu Bootstrap (Bagging):** Khi `bootstrap=True`, mỗi cây rút ngẫu nhiên có hoàn lại $N$ mẫu từ tập Train (trung bình ~63,2% mẫu khác nhau vào mỗi cây).
2. **Chọn ngẫu nhiên tập con đặc trưng:** Tại từng nút chia nhánh, mỗi cây chỉ xét `max_features` đặc trưng ngẫu nhiên để các cây đa dạng và không quá giống nhau.
3. **Huấn luyện độc lập:** Xây lần lượt `n_estimators` cây với hạt giống riêng `tree_seed` sinh từ `random_state`.
4. **Tổng hợp dự đoán:** Đưa mẫu mới đi qua tất cả các cây rồi lấy trung bình cộng kết quả làm giá nhà dự đoán cuối cùng.

## 5. Yêu cầu tiền xử lý
- Không phụ thuộc thang đo và chịu ngoại lai tốt, dùng chung bộ `StandardScaler` trong `Pipeline` để đối chuẩn công bằng với MLP PyTorch và Hồi quy tuyến tính.
