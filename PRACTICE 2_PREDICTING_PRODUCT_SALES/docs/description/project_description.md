# MÔ TẢ DỰ ÁN — BÀI THỰC HÀNH 2: DỰ ĐOÁN DOANH SỐ SẢN PHẨM (NHÓM 3)

## 1. Tên dự án
Dự đoán doanh số bán hàng cho từng đơn hàng trên sàn thương mại điện tử.

## 2. Bài toán đặt ra
Một cửa hàng bán quần áo trực tuyến muốn dự đoán trước giá trị tiền hàng của mỗi đơn đặt hàng dựa trên thông tin sản phẩm, số lượng, hình thức giao hàng, thời điểm đặt và khu vực giao. Kết quả dự đoán giúp cửa hàng chủ động ước tính doanh thu, lên kế hoạch nhập hàng tồn kho và điều chỉnh chương trình bán hàng hợp lý.

## 3. Bộ dữ liệu sử dụng
- **Nguồn tệp:** `data/raw/Amazon Sale Report.csv` (dữ liệu giao dịch thực tế trên sàn Amazon Ấn Độ).
- **Quy mô ban đầu:** 128.975 dòng đơn hàng với 24 cột thông tin, thu thập trong khoảng từ ngày **31/03/2022 đến 29/06/2022** (gồm 3 tháng đủ dữ liệu là tháng 4, 5, 6 và 1 ngày lẻ 31/03 có 171 đơn).
- **Quy mô sau làm sạch:** 102.852 đơn hàng hợp lệ với 12 cột thông tin có ích.

## 4. Đầu vào và đầu ra của hệ thống
- **Đầu vào (thông tin một đơn hàng):** Ngành hàng (`Category`), kích cỡ (`Size`), số lượng mua (`Qty`), ngày đặt hàng (`Date`), bên xử lý đơn (`Fulfilment`), gói giao hàng (`ship-service-level`), trạng thái bưu tá (`Courier Status`), bang nhận hàng (`ship-state`), có áp mã khuyến mãi hay không (`promotion-ids`) và loại khách mua lẻ hay mua sỉ (`B2B`).
- **Đầu ra:** Số tiền doanh số dự đoán của đơn hàng theo đơn vị tiền Rupee Ấn Độ (**INR**).

## 5. Đối tượng sử dụng
- **Trong môn học:** Giảng viên và sinh viên môn Học máy, dùng để đánh giá quy trình xử lý dữ liệu và khả năng tự cài đặt thuật toán hồi quy.
- **Hướng ứng dụng thực tế:** Chủ cửa hàng trực tuyến và bộ phận kinh doanh cần công cụ ước lượng nhanh doanh số cho từng kịch bản đơn hàng.

## 6. Phạm vi thực hiện và tiêu chí đánh giá
- **Phạm vi thực hiện:** Khám phá dữ liệu, làm sạch và tạo đặc trưng, tự viết 3 thuật toán hồi quy bằng Python và NumPy (Hồi quy tuyến tính, Cây quyết định hồi quy, Rừng ngẫu nhiên hồi quy), tìm siêu tham số tối ưu, đánh giá độc lập trên tập kiểm tra và xây dựng sổ tay chạy thử dự đoán đơn hàng mới (`notebooks/demo.ipynb`).
- **Không thực hiện trong bài lab:** Không xây dựng máy chủ thương mại cỡ lớn và không dùng mô hình chuỗi thời gian nhiều bước.
- **Tiêu chí đánh giá:** Kiểm định trên tập kiểm tra độc lập (20% dữ liệu, 20.571 đơn hàng) bằng đủ **5 độ đo hồi quy** quy đổi về đơn vị tiền thật INR: Hệ số xác định ($R^2$), sai số chuẩn (RMSE), sai số tuyệt đối trung bình (MAE), bình phương sai số trung bình (MSE) và sai số phần trăm trung bình (MAPE).
