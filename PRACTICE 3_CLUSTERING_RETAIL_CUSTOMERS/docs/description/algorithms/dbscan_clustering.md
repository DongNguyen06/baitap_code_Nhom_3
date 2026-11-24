# DBSCAN (Phân Cụm Theo Mật Độ Và Lọc Nhiễu)

*(Mã nguồn tự cài đặt: `models/algorithms/dbscan.py`)*

## 1. Thuật toán này làm gì?
Tự động phát hiện các vùng khách hàng tập trung **dày đặc (mật độ cao)** tách biệt nhau bởi các khoảng trống thưa thớt mà **không cần cho trước số cụm `K`**. Những khách hàng nằm lẻ loi ở vùng rìa thưa thớt sẽ được tách riêng làm **điểm nhiễu / ngoại lai (gán nhãn `-1`)** thay vì ép vào một cụm nào đó.

## 2. Đầu vào và đầu ra
- **Đầu vào:** Ma trận đặc trưng số 2D đã chuẩn hóa bằng `StandardScaler` (`Annual_Income_k$`, `Spending_Score`, kích thước `200 × 2`), bán kính lân cận `eps` và ngưỡng mật độ `min_samples`.
- **Mô hình học được:** Danh sách chỉ số điểm lõi `core_sample_indices_`, tọa độ điểm lõi `components_`, số cụm mật độ tìm được `n_clusters_` và số điểm nhiễu `n_noise_`.
- **Đầu ra:** Mảng nhãn `labels_` gồm các cụm `0, 1, ..., C - 1` và nhãn `-1` dành cho điểm nhiễu.

## 3. Cách hoạt động trong code
1. **Tính khoảng cách & tìm láng giềng:** Tính ma trận khoảng cách Euclidean giữa mọi cặp điểm (`200 × 200`); với mỗi điểm $i$, tìm toàn bộ các điểm $j$ thỏa mãn $\|x_i - x_j\|_2 \le \text{eps}$.
2. **Phân loại điểm lõi (Core point):** Điểm nào có ít nhất `min_samples` điểm nằm trong bán kính `eps` (tính cả chính nó) là **điểm lõi**.
3. **Mở rộng cụm bằng hàng đợi BFS:**
   - Khởi tạo toàn bộ nhãn bằng `-1`.
   - Khi gặp một điểm lõi chưa có cụm, mở cụm mới `cluster_id` và đưa các láng giềng của nó vào hàng đợi `deque`.
   - Lần lượt lấy từng điểm trong hàng đợi gán vào cụm hiện tại; nếu điểm đó cũng là điểm lõi thì tiếp tục đưa các láng giềng chưa có cụm của nó vào hàng đợi để lan rộng cụm.
4. **Cô lập điểm nhiễu:** Mọi điểm không nằm trong bán kính `eps` của bất kỳ điểm lõi nào giữ nguyên nhãn `-1`.

## 4. Các tham số chính trong code (`__init__`)
- `eps` *(mặc định `0.5`, chọn tối ưu qua quét lưới: `0.35`)*: bán kính vùng lân cận xung quanh mỗi điểm trên thang đo đã chuẩn hóa.
- `min_samples` *(mặc định `5`, chọn tối ưu qua quét lưới: `5`)*: số điểm tối thiểu trong bán kính `eps` để tạo thành một điểm lõi.

## 5. Cách chọn tham số, kết quả và lưu ý dữ liệu
- **Chọn tham số:** Quét 24 cấu hình lưới (`eps ∈ [0,25..0,50]`, `min_samples ∈ [3..6]`) theo đủ 3 độ đo với giới hạn tỷ lệ nhiễu $\le 25\%$; cặp **`eps = 0,35, min_samples = 5`** đạt kết quả cao nhất.
- **Kết quả thực tế (2D):** Phát hiện **`6` cụm mật độ** và cô lập **`23` điểm nhiễu (`11,5%`)**. Trên `177/200` mẫu thuộc cụm đạt `Silhouette = 0,5577`, `Davies–Bouldin = 0,5106`, `Calinski–Harabasz = 245,36`.
- **Lưu ý dữ liệu:** Rất nhạy với thang đo và số chiều (nên bắt buộc dùng `StandardScaler`, ở không gian 4D mật độ bị loãng vỡ thành `18` cụm nhỏ); ngoài ra DBSCAN không có hàm `predict()` cho khách hàng mới nên đóng vai trò phân tích mật độ và phát hiện ngoại lai bổ trợ cho K-Means.
