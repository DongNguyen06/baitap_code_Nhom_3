# K-Means Clustering (Phân Cụm Theo Tâm Cụm)

*(Mã nguồn tự cài đặt: `models/algorithms/k_means.py`)*

## 1. Thuật toán này làm gì?
Tự động chia `N` khách hàng thành `K` nhóm sao cho các khách hàng trong cùng một nhóm nằm gần nhau nhất quanh **tâm cụm (centroid)** của nhóm đó. Cụ thể, thuật toán tìm vị trí `K` tâm cụm để tổng bình phương khoảng cách nội cụm (WCSS / Inertia) là nhỏ nhất:

$$\text{WCSS} = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$$

Trong bài thực hành, K-Means đạt kết quả tốt nhất trên đủ 200 khách hàng và hỗ trợ trực tiếp hàm `predict()` để phân nhóm khách hàng mới ở `demo.ipynb`.

## 2. Đầu vào và đầu ra
- **Đầu vào:** Ma trận đặc trưng số đã chuẩn hóa bằng `StandardScaler` — không gian chính 2D gồm `Annual_Income_k$` và `Spending_Score` (`200 × 2`), cùng số cụm `n_clusters`.
- **Mô hình học được:** Tọa độ `K` tâm cụm `cluster_centers_` và tổng sai số nội cụm `inertia_`.
- **Đầu ra:** Mảng nhãn cụm `labels_` nhận giá trị từ `0` đến `K - 1` cho từng khách hàng.

## 3. Cách hoạt động trong code
1. **Khởi tạo `K` tâm cụm (`k-means++`):** Chọn tâm đầu tiên ngẫu nhiên; các tâm tiếp theo ưu tiên chọn những điểm nằm xa các tâm đã có (xác suất tỷ lệ với $D(x)^2$) để các tâm trải đều ngay từ đầu.
2. **Bước gán cụm:** Tính khoảng cách Euclidean từ mỗi khách hàng tới cả `K` tâm và gán vào tâm gần nhất.
3. **Bước cập nhật tâm:** Tính lại tọa độ mỗi tâm bằng trung bình cộng tọa độ các điểm trong cụm (nếu cụm bị rỗng, đặt lại tâm tại điểm đang xa tâm của nó nhất).
4. **Lặp và chọn nghiệm tốt nhất:** Lặp bước 2–3 cho đến khi tổng độ dịch chuyển các tâm nhỏ hơn `tol` hoặc chạm `max_iter`. Chạy lặp lại `n_init` lần khởi tạo độc lập và giữ lại lần cho `inertia_` nhỏ nhất để tránh kẹt cực tiểu cục bộ.
5. **Dự đoán khách mới (`predict`):** Chuẩn hóa tọa độ khách mới rồi gán vào tâm cụm có khoảng cách Euclidean ngắn nhất.

## 4. Các tham số chính trong code (`__init__`)
- `n_clusters` *(mặc định `5`, tối ưu qua Elbow & 3 độ đo: `5`)*: số lượng cụm `K` cần chia.
- `init` *(mặc định `'k-means++'`, hỗ trợ thêm `'random'`)*: cách chọn vị trí tâm cụm ban đầu.
- `n_init` *(mặc định `10`)*: số lần khởi tạo lại để chọn nghiệm có WCSS thấp nhất.
- `max_iter` *(mặc định `300`)*: số vòng lặp tối đa trong mỗi lần chạy.
- `tol` *(mặc định `1e-4`)*: ngưỡng dịch chuyển tâm để coi là đã hội tụ và dừng sớm.
- `random_state` *(mặc định `42`)*: hạt giống cố định ngẫu nhiên giúp tái lặp kết quả.

## 5. Cách chọn tham số, kết quả và lưu ý dữ liệu
- **Chọn `K`:** Quét `K = 2..10` bằng phương pháp Khuỷu tay (Elbow / WCSS) kết hợp đủ 3 độ đo nội tại; `K = 5` nằm đúng điểm gập (`WCSS = 65,57`) đồng thời cho kết quả tốt nhất.
- **Kết quả thực tế (2D, `200` khách):** `Silhouette = 0,5547`, `Davies–Bouldin = 0,5722`, `Calinski–Harabasz = 248,65`.
- **Lưu ý dữ liệu:** Phù hợp với cụm có dáng gọn tròn; bắt buộc chuẩn hóa `StandardScaler` trước khi chạy và loại bỏ cột định danh `CustomerID`.
