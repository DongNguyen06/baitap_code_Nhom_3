# Multilayer Perceptron Regressor (Mạng Nơ-ron Đa tầng — PyTorch)

## 1. Mục tiêu
- Giải bài toán hồi quy phi tuyến: dự đoán giá nhà liên tục (`house_price_k_usd`) từ 12 đặc trưng đã chuẩn hóa mà không cần giả định quan hệ đường thẳng.
- Được cài đặt trong `models/algorithms/multilayer_perceptron.py` (lớp `MLPRegressorPyTorch`) bằng **PyTorch**, kế thừa `BaseEstimator, RegressorMixin` để chạy trực tiếp với `Pipeline` và `GridSearchCV`.

## 2. Đầu vào, đầu ra & 6 tham số khởi tạo (`__init__`)
- **Đầu vào:** Ma trận đặc trưng 12 chiều đã chuẩn hóa `StandardScaler` ($X \in \mathbb{R}^{N \times 12}$).
- **Đầu ra:** Vector giá nhà dự đoán liên tục $\hat{y} \in \mathbb{R}^N$ (đơn vị `$1,000 USD`).
- **6 tham số khởi tạo khớp 1–1 với code:**
  - `hidden_layers` (mặc định `(32, 16)`): số nơ-ron từng lớp ẩn; sau GridSearchCV chọn tối ưu `(64, 32)` với tổng `2,945` tham số.
  - `learning_rate` (mặc định `0.001`): tốc độ học của bộ tối ưu `Adam` (tối ưu sau dò: `0.003`).
  - `epochs` (mặc định `100`): số lượt duyệt toàn bộ tập huấn luyện (tối ưu sau dò: `200`).
  - `batch_size` (mặc định `32`): số mẫu mỗi mini-batch cập nhật trọng số.
  - `weight_decay` (mặc định `0.01`): hệ số điều chuẩn $L_2$ phạt trọng số lớn (tối ưu sau dò: `0.1`).
  - `random_state` (mặc định `42`): hạt giống cố định trên `torch.manual_seed` và `torch.Generator` để tái lập kết quả.

## 3. Hàm mất mát & Bộ tối ưu
- **Hàm mất mát:** Sai số bình phương trung bình `nn.MSELoss()`:
  $$J(W, b) = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$
- **Bộ tối ưu:** `torch.optim.Adam` tự điều chỉnh bước nhảy cho từng trọng số.

## 4. Nguyên lý hoạt động từng bước
1. **Dựng mạng `nn.Sequential`:** Ghép nối tiếp các tầng `nn.Linear -> nn.ReLU` theo `hidden_layers`, kết thúc bằng tầng ra tuyến tính `nn.Linear(last_hidden, 1)` để xuất trực tiếp giá trị thực.
2. **Lan truyền tiến (Forward):** Ở mỗi mini-batch xáo trộn theo `torch.randperm`, tính đầu ra dự đoán $\hat{y}$ qua các tầng `ReLU(XW + b)`.
3. **Lan truyền ngược & cập nhật (Backward & Step):** Gọi `optimizer.zero_grad()`, tính mất mát `MSELoss`, gọi `loss.backward()` để tính đạo hàm và `optimizer.step()` để cập nhật trọng số.
4. **Theo dõi & lưu mô hình:** Sau mỗi epoch, chuyển `eval()` + `torch.no_grad()` để ghi nhận MSE/MAE trên Train và Validation nội bộ; sau huấn luyện cuối, lưu trọn trọng số và siêu tham số vào `mlp_house_price.pt` (`torch.save` / `torch.load(..., weights_only=True)`).

## 5. Yêu cầu tiền xử lý
- **Bắt buộc chuẩn hóa `StandardScaler`** (trung bình 0, độ lệch chuẩn 1): các đặc trưng gốc lệch biên độ hàng trăm lần (`TAX` tới 711 trong khi `NOX` dưới 1); nếu không chuẩn hóa, gradient của `Adam` sẽ lệch hướng và hội tụ kém.
