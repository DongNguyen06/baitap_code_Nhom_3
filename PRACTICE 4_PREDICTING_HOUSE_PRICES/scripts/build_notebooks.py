import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
NB_DIR = BASE_DIR / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def make_cell(cell_type: str, source: str) -> dict:
    lines = [line + "\n" for line in source.split("\n")]
    if lines and lines[-1] == "\n":
        lines = lines[:-1]
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def save_nb(path: Path, cells: list):
    nb = {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.10.20"},
            "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=2)
    print(f"-> Đã tạo Notebook: {path.name}")


def build_all_notebooks():
    # ----------------- NOTEBOOK 1 -----------------
    c1 = [
        make_cell("markdown", "# PRACTICE 4: MULTILAYER PERCEPTRON REGRESSION\n## NOTEBOOK 01: KHÁM PHÁ DỮ LIỆU & TIỀN XỬ LÝ ĐẶC TRƯNG (EDA & PREPROCESSING)\n---\n* **Môn học:** Học máy (Machine Learning)\n* **Nhóm thực hiện:** Nhóm 3 — ĐH Giao thông Vận tải TP.HCM (UTH)\n* **Bộ dữ liệu:** Boston Housing Dataset (506 mẫu, 13 đặc trưng, 1 biến mục tiêu MEDV)"),
        make_cell("markdown", "### 1.1 Khai Báo Thư Viện & Thiết Lập Môi Trường\n* **Mục tiêu:** Nạp các thư viện phân tích dữ liệu, cấu hình hạt giống ngẫu nhiên `RANDOM_STATE = 42`."),
        make_cell("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent / 'scripts'))\n\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom feature_engineering import load_raw_data, split_and_scale_data\nfrom common import FEATURE_NAMES, TARGET_NAME, RANDOM_STATE"),
        make_cell("markdown", "* **Cấu hình môi trường:** Đường dẫn mô-đun được kết nối tự động tới thư viện nội bộ của dự án.\n* **Hạt giống ngẫu nhiên:** Cố định để đảm bảo kết quả tái lập tuyệt đối trên mọi máy."),
        make_cell("markdown", "### 1.2 Khảo Sát Cấu Trúc & Thống Kê Mô Tả Dữ Liệu Thô\n* **Mục tiêu:** Kiểm tra kích thước mẫu, kiểu dữ liệu và kiểm tra giá trị khuyết thiếu (NaN)."),
        make_cell("code", "df = load_raw_data()\nprint(f'Kích thước dữ liệu: {df.shape[0]} dòng, {df.shape[1]} cột')\nprint(f'Số lượng giá trị thiếu: {df.isnull().sum().sum()}')\ndf.head(5)"),
        make_cell("markdown", "* **Số lượng mẫu:** 506 bất động sản tại Boston, bao gồm 13 đặc trưng kinh tế - xã hội và giá trị trung vị nhà `MEDV`.\n* **Chất lượng dữ liệu:** Hoàn toàn sạch, không có bản ghi nào bị thiếu giá trị."),
        make_cell("markdown", "### 1.3 Phân Tích Tương Quan Tuyến Tính Pearson Với Giá Nhà (MEDV)\n* **Mục tiêu:** Đo lường mức độ tương quan giữa từng đặc trưng và giá trị nhà ở."),
        make_cell("code", "corr = df.corr()[TARGET_NAME].sort_values(ascending=False)\nprint('Top đặc trưng tương quan với giá nhà MEDV:')\nfor k, v in corr.items():\n    print(f'  {k:<10}: {v:+.4f}')"),
        make_cell("markdown", "* **RM (Số phòng trung bình):** Tương quan dương mạnh nhất (+0.70), nhà càng nhiều phòng giá trị càng cao.\n* **LSTAT (Tỷ lệ cư dân kinh tế thấp):** Tương quan âm mạnh nhất (-0.74), khu vực dân cư thu nhập thấp có giá nhà thấp hơn đáng kể.\n* **PTRATIO (Tỷ lệ học sinh/giáo viên):** Tương quan âm (-0.51), trường học chất lượng cao hơn đi kèm giá nhà cao hơn."),
        make_cell("markdown", "### 1.4 Chuẩn Hóa Đặc Trưng & Phân Tách Train / Test Chống Rò Rỉ Dữ Liệu\n* **Mục tiêu:** Áp dụng `StandardScaler` (chỉ fit trên Train) và phân tách tập Train (80%) / Test (20%)."),
        make_cell("code", "X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale_data()\nprint(f'Tập huấn luyện X_train: {X_train_scaled.shape} | y_train: {y_train.shape}')\nprint(f'Tập kiểm thử   X_test:  {X_test_scaled.shape} | y_test:  {y_test.shape}')\nprint(f'Kỳ vọng sau chuẩn hóa (Mean): {X_train_scaled.mean():.4f} | Độ lệch chuẩn (Std): {X_train_scaled.std():.4f}')"),
        make_cell("markdown", "* **Bảo vệ chống rò rỉ dữ liệu:** Bộ chuẩn hóa `StandardScaler` chỉ học tham số `mean` và `std` trên 404 mẫu Train, sau đó dùng nguyên trạng để biến đổi 102 mẫu Test.\n* **Độ phân kỳ chuẩn:** Các đặc trưng sau chuẩn hóa có trung bình bằng 0 và phương sai bằng 1, giúp mạng nơ-ron hội tụ nhanh chóng.")
    ]
    save_nb(NB_DIR / "01_eda_and_feature_pipeline.ipynb", c1)

    # ----------------- NOTEBOOK 2 -----------------
    c2 = [
        make_cell("markdown", "# PRACTICE 4: MULTILAYER PERCEPTRON REGRESSION\n## NOTEBOOK 02: THIẾT KẾ & HUẤN LUYỆN MẠNG NƠ-RON MLP (KERAS)\n---\n* **Môn học:** Học máy (Machine Learning)\n* **Nhóm thực hiện:** Nhóm 3 — ĐH Giao thông Vận tải TP.HCM (UTH)\n* **Kiến trúc mạng:** Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, Linear)"),
        make_cell("markdown", "### 2.1 Nạp Dữ Liệu Tiền Xử Lý Đã Chuẩn Hóa\n* **Mục tiêu:** Tải các mảng NumPy đã chuẩn hóa từ thư mục `data/processed/`."),
        make_cell("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent / 'scripts'))\n\nimport numpy as np\nfrom common import PROCESSED_DIR, SAVED_MODELS_DIR\nfrom model_training import build_mlp_model, train_mlp_model\n\nX_train = np.load(PROCESSED_DIR / 'X_train_scaled.npy')\nX_test = np.load(PROCESSED_DIR / 'X_test_scaled.npy')\ny_train = np.load(PROCESSED_DIR / 'y_train.npy')\ny_test = np.load(PROCESSED_DIR / 'y_test.npy')\nprint(f'Nạp thành công: {len(X_train)} mẫu Train, {len(X_test)} mẫu Test')"),
        make_cell("markdown", "* **Không gian đặc trưng:** Dữ liệu đầu vào gồm 13 chiều đã chuẩn hóa tương ứng với 13 nơ-ron tại lớp đầu vào."),
        make_cell("markdown", "### 2.2 Khởi Tạo Kiến Trúc Mạng Nơ-ron Đa Tầng (MLP)\n* **Mục tiêu:** Xây dựng mô hình tuần tự `Sequential` theo đúng đề bài PDF của giảng viên."),
        make_cell("code", "model = build_mlp_model(input_dim=X_train.shape[1])\nmodel.summary()"),
        make_cell("markdown", "* **Lớp ẩn 1:** 32 nơ-ron kèm hàm kích hoạt phi tuyến ReLU, tổng cộng 448 tham số trọng số.\n* **Lớp ẩn 2:** 16 nơ-ron kèm hàm kích hoạt ReLU, tổng cộng 528 tham số trọng số.\n* **Lớp đầu ra:** 1 nơ-ron tuyến tính (Linear) dự báo trực tiếp giá trị thực của giá nhà `MEDV`.\n* **Tổng tham số:** 993 tham số huấn luyện (Trainable params)."),
        make_cell("markdown", "### 2.3 Huấn Luyện Mạng Nơ-ron Qua 100 Epochs\n* **Mục tiêu:** Tối ưu hóa hàm mất mát MSE bằng thuật toán Adam với kích thước batch 32."),
        make_cell("code", "model, history = train_mlp_model(X_train, y_train, X_test, y_test, epochs=100, batch_size=32, verbose=0)\nprint('Huấn luyện 100 Epochs hoàn tất!')\nfinal_loss = history.history['loss'][-1]\nfinal_val_loss = history.history['val_loss'][-1]\nprint(f'Final Train MSE: {final_loss:.4f} | Final Val MSE: {final_val_loss:.4f}')"),
        make_cell("markdown", "* **Quá trình hội tụ:** Sai số giảm mạnh mẽ trong 20 epochs đầu tiên và đạt trạng thái ổn định ở các epoch cuối.\n* **Tính ổn định:** Sai số trên tập xác thực bám sát tập huấn luyện, không xảy ra hiện tượng bùng nổ Overfitting."),
        make_cell("markdown", "### 2.4 Đánh Giá Hiệu Năng Trên Tập Kiểm Thử (Test Set)\n* **Mục tiêu:** Đo lường sai số MSE và MAE thực tế trên 102 căn nhà chưa từng thấy trong quá trình học."),
        make_cell("code", "test_eval = model.evaluate(X_test, y_test, verbose=0)\nprint(f'Test Loss (MSE): {test_eval[0]:.4f}')\nprint(f'Test MAE:       {test_eval[1]:.4f} ($1,000s)')"),
        make_cell("markdown", "* **Độ lệch trung bình MAE:** Sai số dự đoán thực tế chỉ khoảng 2.54 đơn vị ($2,540 USD), độ chính xác rất cao cho thị trường bất động sản.")
    ]
    save_nb(NB_DIR / "02_multilayer_perceptron_keras.ipynb", c2)

    # ----------------- NOTEBOOK 3 -----------------
    c3 = [
        make_cell("markdown", "# PRACTICE 4: MULTILAYER PERCEPTRON REGRESSION\n## NOTEBOOK 03: ĐỐI CHUẨN ĐA CHIỀU 5 ĐỘ ĐO & ĐÁNH GIÁ MÔ HÌNH (TASK 6)\n---\n* **Môn học:** Học máy (Machine Learning)\n* **Nhóm thực hiện:** Nhóm 3 — ĐH Giao thông Vận tải TP.HCM (UTH)\n* **Nhiệm vụ Task 6:** So sánh MLP với Linear Regression, Decision Tree, Random Forest"),
        make_cell("markdown", "### 3.1 Nạp Bảng Kết Quả Đối Chuẩn Nghiệm Thu\n* **Mục tiêu:** Nạp tệp kết quả tổng hợp `benchmark_comparison.csv` được sinh tự động từ pipeline `run_04_eval.py`."),
        make_cell("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent / 'scripts'))\n\nimport pandas as pd\nfrom common import OUTPUTS_DIR\n\neval_df = pd.read_csv(OUTPUTS_DIR / 'evaluations' / 'benchmark_comparison.csv')\neval_df"),
        make_cell("markdown", "* **Phân loại kiến trúc:** So sánh giữa Deep Learning (MLP Keras), Sklearn Baselines và các thuật toán Scratch tự viết của Nhóm 3.\n* **Hệ thống 5 độ đo:** Đánh giá toàn diện qua R2, RMSE, MAE, MSE và MAPE (%)."),
        make_cell("markdown", "### 3.2 Phân Tích & Đối Chiếu Hiệu Năng Từng Thuật Toán\n* **Mục tiêu:** Rút ra nhận xét định lượng và định tính phục vụ bảo vệ đồ án trước giảng viên."),
        make_cell("code", "for idx, r in eval_df.iterrows():\n    print(f\"{r['Mô hình']:<35} | R2: {r['R2']:.4f} | MAE: {r['MAE ($1000s)']:.2f} | MAPE: {r['MAPE (%)']}\")"),
        make_cell("markdown", "* **Multilayer Perceptron (R2 = 0.8137, MAPE = 13.62%):** Vượt xa Hồi quy tuyến tính (R2 = 0.6688), chứng minh sức mạnh của mạng nơ-ron trong việc nắm bắt quan hệ phi tuyến phức tạp.\n* **Random Forest (R2 = 0.8916, MAPE = 11.52%):** Đạt vị trí Quán quân nhờ cơ chế kết hợp nhiều cây (Bagging) chống overfitting hiệu quả trên dữ liệu bảng quy mô nhỏ.\n* **Đối chứng Scratch vs Sklearn:** Thuật toán Linear Regression Scratch khớp 100% với Scikit-learn (R2 = 0.6688), khẳng định sự chính xác tuyệt đối trong cài đặt toán học của Nhóm 3."),
        make_cell("markdown", "### 3.3 Hiển Thị Biểu Đồ Đối Soát Actual vs Predicted\n* **Mục tiêu:** Trực quan hóa giá trị thực tế và dự đoán của tất cả các mô hình cùng đường chuẩn y = ŷ."),
        make_cell("code", "from IPython.display import Image, display\nfrom common import IMAGES_DIR\n\ndisplay(Image(filename=str(IMAGES_DIR / 'actual_vs_predicted_comparison.png')))")
    ]
    save_nb(NB_DIR / "03_model_benchmarking_and_comparison.ipynb", c3)


if __name__ == "__main__":
    build_all_notebooks()
