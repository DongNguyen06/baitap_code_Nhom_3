from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import IMAGES_DIR, SAVED_MODELS_DIR, METADATA_JSON


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Tính toán bộ 5 độ đo thẩm định mô hình hồi quy:
    - R2 Score: Tỷ lệ phương sai giải thích được (càng gần 1 càng tốt)
    - MSE: Sai số toàn phương trung bình
    - RMSE: Căn bậc hai sai số toàn phương trung bình ($1,000s)
    - MAE: Độ lệch tuyệt đối trung bình ($1,000s)
    - MAPE (%): Phần trăm sai số tuyệt đối trung bình
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    non_zero = y_true != 0
    mape = np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0

    return {
        "R2": round(float(r2), 4),
        "MSE": round(float(mse), 4),
        "RMSE": round(float(rmse), 4),
        "MAE": round(float(mae), 4),
        "MAPE (%)": round(float(mape), 2)
    }


def plot_mlp_learning_curve(history_dict: dict, filename: str = "model_01_mlp_learning_curve.png") -> Path:
    """Vẽ đường cong học tập Loss (MSE) và MAE qua 100 Epochs của mạng MLP."""
    epochs_range = range(1, len(history_dict["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs_range, history_dict["loss"], label="Train Loss (MSE)", color="#1f77b4", linewidth=2)
    ax1.plot(epochs_range, history_dict["val_loss"], label="Validation Loss (MSE)", color="#d62728", linestyle="--", linewidth=2)
    ax1.set_title("Quá Trình Giảm Thiểu Mất Mát (Loss vs Epochs)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Squared Error (MSE)")
    ax1.legend()
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(epochs_range, history_dict["mae"], label="Train MAE", color="#2ca02c", linewidth=2)
    ax2.plot(epochs_range, history_dict["val_mae"], label="Validation MAE", color="#ff7f0e", linestyle="--", linewidth=2)
    ax2.set_title("Độ Lệch Tuyệt Đối Trung Bình (MAE vs Epochs)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean Absolute Error (MAE)")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Model 01: Đường Cong Học Tập Mạng Nơ-ron MLP (100 Epochs)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_p = IMAGES_DIR / filename
    plt.savefig(out_p, dpi=200)
    plt.close(fig)

    # Giữ bản sao tên cũ tương thích ngược
    if filename != "mlp_learning_curve.png":
        shutil.copyfile(out_p, IMAGES_DIR / "mlp_learning_curve.png")
    return out_p


def plot_actual_vs_predicted_grid(results_dict: dict, y_test: np.ndarray, filename: str = "model_02_actual_vs_predicted.png") -> Path:
    """
    Vẽ lưới biểu đồ 2x2 so sánh Actual vs Predicted cho 4 mô hình kèm đủ 5 độ đo trên tiêu đề.
    """
    models = list(results_dict.keys())
    n_models = len(models)
    cols = 2
    rows = (n_models + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(14, 5.2 * rows), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)

    min_val = min(y_test.min(), min(r["y_pred"].min() for r in results_dict.values())) - 2
    max_val = max(y_test.max(), max(r["y_pred"].max() for r in results_dict.values())) + 2

    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]

    for idx, (name, res) in enumerate(results_dict.items()):
        ax = axes[idx]
        y_pred = res["y_pred"]
        metrics = res["metrics"]

        ax.scatter(y_test, y_pred, color=colors[idx % len(colors)], alpha=0.68, edgecolors="k", s=42, label="Dự đoán kiểm thử")
        ax.plot([min_val, max_val], [min_val, max_val], color="#dc2626", linestyle="--", linewidth=1.8, label="Đường lý tưởng (y = ŷ)")

        ax.set_title(
            f"{name}\n"
            f"R² = {metrics['R2']:.4f} | MSE = {metrics['MSE']:.2f} | RMSE = {metrics['RMSE']:.2f}\n"
            f"MAE = {metrics['MAE']:.2f} | MAPE = {metrics['MAPE (%)']:.2f}%",
            fontsize=10, fontweight="bold"
        )
        ax.set_xlabel("Giá Thực Tế (MEDV - $1,000s)")
        ax.set_ylabel("Giá Dự Đoán (MEDV - $1,000s)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5)

    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("Model 02: Đối Soát Giá Trị Thực Tế vs Dự Đoán (Actual vs Predicted — 5 Độ đo)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    output_path = IMAGES_DIR / filename
    plt.savefig(output_path, dpi=200)
    plt.close(fig)

    if filename != "actual_vs_predicted_comparison.png":
        shutil.copyfile(output_path, IMAGES_DIR / "actual_vs_predicted_comparison.png")
    return output_path


def plot_residuals_grid(results_dict: dict, y_test: np.ndarray, filename: str = "model_03_residuals.png") -> Path:
    """Vẽ lưới biểu đồ phần dư (Residual Plot: e = y - y_hat vs y_hat) cho 4 mô hình."""
    models = list(results_dict.keys())
    n_models = len(models)
    cols = 2
    rows = (n_models + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)
    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]

    for idx, (name, res) in enumerate(results_dict.items()):
        ax = axes[idx]
        y_pred = res["y_pred"]
        residuals = y_test - y_pred
        m = res["metrics"]

        ax.scatter(y_pred, residuals, color=colors[idx % len(colors)], alpha=0.68, edgecolors="k", s=40, label="Phần dư e = y - ŷ")
        ax.axhline(0, color="#dc2626", linestyle="--", linewidth=1.8, label="Đường sai số 0 (e = 0)")
        ax.set_title(
            f"{name}\nMean Residual = {residuals.mean():+.3f} | RMSE = {m['RMSE']:.2f} | MAE = {m['MAE']:.2f}",
            fontsize=10.5, fontweight="bold"
        )
        ax.set_xlabel("Giá Dự Đoán ŷ ($1,000s)")
        ax.set_ylabel("Phần Dư Sai Số e = y - ŷ ($1,000s)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5)

    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("Model 03: Phân Tích Phân Phối Phần Dư Sai Số (Residual Diagnostics)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_p = IMAGES_DIR / filename
    plt.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def plot_performance_comparison(eval_df: pd.DataFrame, filename: str = "model_04_performance_comparison.png") -> Path:
    """Vẽ biểu đồ cột so sánh trực diện cả 5 độ đo (R², RMSE, MAE, MSE, MAPE %) giữa 4 mô hình."""
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.8))
    short_names = [
        m.replace("Multilayer Perceptron (Keras)", "MLP (Keras)")
         .replace(" (Scratch Nhóm 3)", "\n(Scratch)")
        for m in eval_df["Mô hình"].tolist()
    ]
    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"][:len(short_names)]

    mape_numeric = [float(str(v).replace("%", "")) for v in eval_df["MAPE (%)"]]
    specs = [
        ("R² Score (Cao hơn tốt hơn)", eval_df["R2"].tolist(), "{:.4f}"),
        ("RMSE - $1000s (Thấp hơn tốt hơn)", eval_df["RMSE ($1000s)"].tolist(), "{:.2f}"),
        ("MAE - $1000s (Thấp hơn tốt hơn)", eval_df["MAE ($1000s)"].tolist(), "{:.2f}"),
        ("MSE (Thấp hơn tốt hơn)", eval_df["MSE"].tolist(), "{:.2f}"),
        ("MAPE % (Thấp hơn tốt hơn)", mape_numeric, "{:.2f}%")
    ]

    for ax, (title, vals, fmt) in zip(axes, specs):
        bars = ax.bar(short_names, vals, color=colors, width=0.55, edgecolor="black", alpha=0.88)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.tick_params(axis="x", labelsize=8.5)
        max_v = max(vals) if vals else 1.0
        ax.set_ylim(0, max_v * 1.18)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_v * 0.02,
                fmt.format(v),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold"
            )

    plt.suptitle("Model 04: Đối Chuẩn Trực Diện 5 Độ Đo Hiệu Năng Trên Tập Kiểm Thử (Hold-out Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_p = IMAGES_DIR / filename
    plt.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def export_model_metadata(eval_df: pd.DataFrame, top_features: list) -> Path:
    """Đóng gói metadata.json và best_model.joblib vào models/saved_models/ đồng bộ Practice 1, 2, 3."""
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    records = eval_df.to_dict(orient="records")
    best_row = records[0] if records else {}
    best_name = str(best_row.get("Mô hình", "Multilayer Perceptron (Keras)"))

    rf_path = SAVED_MODELS_DIR / "random_forest.joblib"
    if rf_path.exists():
        shutil.copyfile(rf_path, SAVED_MODELS_DIR / "best_model.joblib")

    metadata = {
        "project_name": "Practice 4: Predicting House Prices (MLP & Scratch Regressors) — Group 3",
        "team": "Nhóm 3 — ĐH Giao thông Vận tải TP.HCM (UTH)",
        "created_at": datetime.now().isoformat(),
        "best_model": best_name,
        "mlp_model_file": "mlp_house_price.h5",
        "best_scratch_model_file": "best_model.joblib",
        "preprocessor_file": "preprocessor.joblib",
        "test_metrics": best_row,
        "models_comparison": records,
        "top_features": top_features
    }
    with open(METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return METADATA_JSON
