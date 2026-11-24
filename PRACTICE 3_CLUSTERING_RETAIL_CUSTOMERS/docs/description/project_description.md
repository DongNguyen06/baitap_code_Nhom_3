# MÔ TẢ DỰ ÁN — BÀI THỰC HÀNH 3: PHÂN CỤM KHÁCH HÀNG BÁN LẺ (NHÓM 3)

## 1. Tên dự án
Phân cụm khách hàng bán lẻ theo đặc điểm nhân khẩu học và thói quen chi tiêu.

## 2. Bài toán đặt ra
Một trung tâm thương mại có danh sách khách hàng thành viên nhưng **chưa có sẵn nhãn phân loại nhóm**. Mục tiêu là dùng **học không giám sát (phân cụm)** để tự động gom những khách hàng có hành vi tương đồng vào cùng một phân khúc, giúp bộ phận tiếp thị hiểu rõ từng nhóm khách và thiết kế chiến dịch chăm sóc phù hợp thay vì gửi cùng một chương trình ưu đãi cho tất cả mọi người.

## 3. Bộ dữ liệu sử dụng
- **Nguồn tệp:** `data/raw/Mall_Customers.csv` (bộ dữ liệu khách hàng trung tâm thương mại).
- **Quy mô:** `200` khách hàng với `5` cột thông tin: `CustomerID`, `Gender`, `Age`, `Annual Income (k$)` và `Spending Score (1-100)`.
- **Chất lượng dữ liệu gốc:** `0` ô bị trống, `0` dòng trùng lặp; gồm `112` khách Nữ (`56,0%`) và `88` khách Nam (`44,0%`).

## 4. Đầu vào và đầu ra của hệ thống
- **Đầu vào:** Thông tin khách hàng gồm giới tính (`Gender`), độ tuổi (`Age`), thu nhập hàng năm (`Annual Income (k$)`) và điểm chi tiêu (`Spending Score (1-100)` — do trung tâm thương mại chấm trên thang 1–100). Riêng `CustomerID` chỉ là mã định danh nên không đưa vào phân cụm.
- **Đầu ra:**
  - Nhãn phân khúc gán cho từng khách hàng và hồ sơ định lượng kèm gợi ý chiến lược bán lẻ cho **5 nhóm khách hàng tiêu biểu (Persona)**.
  - Biểu đồ phân cụm 2D, biểu đồ cây phân cấp (Dendrogram), bản đồ cụm mật độ và mô hình đã đóng gói (`.joblib`) để phân loại nhanh khách hàng mới.

## 5. Đối tượng sử dụng
- **Trong môn học:** Giảng viên và sinh viên môn Học máy, dùng để đánh giá quy trình phân tích dữ liệu, khả năng tự cài đặt thuật toán phân cụm và cách đánh giá mô hình không giám sát.
- **Hướng ứng dụng thực tế:** Bộ phận Tiếp thị (Marketing) và Chăm sóc khách hàng (CRM) tại cửa hàng bán lẻ hoặc trung tâm thương mại.

## 6. Phạm vi thực hiện và tiêu chí đánh giá
- **Phạm vi thực hiện:** Khám phá dữ liệu gốc, làm sạch và chuẩn hóa thang đo, tự cài đặt 3 thuật toán phân cụm bằng Python và NumPy (**K-Means**, **Hierarchical Agglomerative**, **DBSCAN**), thử nghiệm các bộ tham số và không gian đặc trưng (`2D / 3D / 4D`), đánh giá chất lượng phân cụm, lập hồ sơ 5 nhóm khách hàng và xây dựng sổ tay chạy thử phân loại khách mới (`notebooks/demo.ipynb`).
- **Không thực hiện trong bài lab:** Không xây dựng máy chủ API thương mại, không kết nối cơ sở dữ liệu sản xuất thời gian thực và không làm bài tập phụ phân đoạn ảnh.
- **Tiêu chí đánh giá:** Vì dữ liệu không có sẵn nhãn đúng (*ground truth*), cả 3 mô hình được đánh giá và so sánh bằng bộ **3 độ đo nội tại**: **Silhouette Score** (càng cao càng tốt), **Davies–Bouldin Index** (càng nhỏ càng tốt) và **Calinski–Harabasz Score** (càng cao càng tốt); riêng K-Means dùng thêm **phương pháp Khuỷu tay (Elbow / WCSS)** để hỗ trợ chọn số cụm `K`.
