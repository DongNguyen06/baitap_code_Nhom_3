# Hierarchical Agglomerative Clustering (Phân Cụm Phân Cấp Từ Dưới Lên)

*(Mã nguồn tự cài đặt: `models/algorithms/hierarchical.py`)*

## 1. Thuật toán này làm gì?
Xây dựng một **cây gom cụm nhiều tầng (Dendrogram)** theo hướng từ dưới lên: bắt đầu bằng việc coi mỗi khách hàng là một cụm riêng lẻ, sau đó gộp dần hai cụm gần nhau nhất ở từng bước cho đến khi toàn bộ dữ liệu nhập thành một cụm duy nhất. Từ cây này, ta cắt ngang ở độ cao phù hợp để lấy đúng `K` phân khúc mong muốn.

## 2. Đầu vào và đầu ra
- **Đầu vào:** Ma trận đặc trưng số 2D đã chuẩn hóa bằng `StandardScaler` (`Annual_Income_k$`, `Spending_Score`, kích thước `200 × 2`), số cụm cắt lát `n_clusters` và tiêu chí gộp `linkage`.
- **Mô hình học được:** Ma trận liên kết `linkage_matrix_` kích thước `(N - 1) × 4` (tương thích trực tiếp `scipy.cluster.hierarchy.dendrogram`), mỗi dòng ghi `[cụm_1, cụm_2, khoảng_cách_gộp, kích_thước_mới]`, cùng `children_` và `distances_`.
- **Đầu ra:** Mảng nhãn cụm `labels_` từ `0` đến `K - 1` chụp lại tại thời điểm trên cây còn đúng `K` cụm.

## 3. Cách hoạt động trong code
1. **Tính ma trận khoảng cách gốc:** Tính sẵn khoảng cách Euclidean giữa mọi cặp điểm dữ liệu (`200 × 200`).
2. **Khởi tạo `N` cụm đơn lẻ:** Mỗi khách hàng ban đầu là 1 cụm có mã từ `0` đến `N - 1`.
3. **Vòng lặp gộp `N - 1` bước:**
   - Khi số cụm đang hoạt động đúng bằng `n_clusters`, chụp lại nhãn cụm làm kết quả `labels_`.
   - Tính khoảng cách giữa mọi cặp cụm đang hoạt động theo tiêu chí `linkage` (`ward` tối thiểu hóa độ tăng phương sai nội cụm $d(u,v) = \sqrt{\frac{2|u||v|}{|u|+|v|}}\,\|\mu_u - \mu_v\|_2$; `complete` lấy khoảng cách lớn nhất; `average` lấy trung bình mọi cặp điểm).
   - Gộp cặp cụm gần nhau nhất thành cụm mới mang mã `N + bước`, cập nhật tâm cụm và ghi 1 dòng vào `linkage_matrix_`.
4. **Vẽ Dendrogram:** Dùng `linkage_matrix_` để vẽ cây phân cấp và kẻ đường cắt ngang tại khoảng nhảy khoảng cách lớn nhất (`d ≈ 6,90` cho `K = 5`).

## 4. Các tham số chính trong code (`__init__`)
- `n_clusters` *(mặc định `5`)*: số lượng cụm `K` cần cắt ra từ cây phân cấp.
- `linkage` *(mặc định `'ward'`, hỗ trợ `'ward'`, `'complete'`, `'average'`)*: quy tắc đo khoảng cách giữa 2 cụm khi gộp.

## 5. Cách chọn tham số, kết quả và lưu ý dữ liệu
- **Thử nghiệm 3 phép liên kết (`K = 5`, không gian 2D):** `ward` (`Sil = 0,5538`, `DBI = 0,5779`, `CH = 244,41`) cao hơn `complete` (`Sil = 0,5531`, `DBI = 0,5680`, `CH = 247,21`) và vượt xa `average` (`Sil = 0,4794`, `DBI = 0,6433`, `CH = 143,59`).
- **Đường cắt Dendrogram:** Khoảng cách gộp tăng vọt từ `4,35` lên `9,45`, nên đường cắt tại `d ≈ 6,90` tách rõ đúng `5` nhánh cụm.
- **Lưu ý dữ liệu:** Rất hiệu quả và trực quan với tập dữ liệu cỡ nhỏ (`N = 200`), nhưng không có hàm `predict()` cho khách hàng mới và cần chuẩn hóa `StandardScaler` vì tính trên khoảng cách Euclidean.
