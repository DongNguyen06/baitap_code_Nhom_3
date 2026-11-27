"""
Module: model_evaluation.py
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Mục tiêu: Tính 5 độ đo hồi quy, vẽ 4 biểu đồ thẩm định (model_01..04, không nhân bản ảnh trùng),
chọn mô hình tốt nhất tự động (R2 cao nhất, hòa ưu tiên RMSE thấp hơn) và xuất metadata.json.
"""
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    FEATURE_NAMES,
    IMAGES_DIR,
    METADATA_JSON,
    SAVED_MODELS_DIR,
    TARGET_NAME,
)
from scripts.model_training import MODEL_FILE_MAP


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Tính toán bộ 5 độ đo hồi quy trên thang giá nhà thực ($1,000 USD):
    - R2, MSE, RMSE, MAE, MAPE (%).
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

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
        "MAPE (%)": round(float(mape), 2),
    }


def plot_mlp_learning_curve(history_dict: dict, filename: str = "model_01_mlp_learning_curve.png") -> Path:
    """Vẽ đường cong học tập Loss (MSE) và MAE trung bình 5-Fold CV của mạng MLP PyTorch (không chạm Test)."""
    n_epochs = len(history_dict["loss"])
    epochs_range = range(1, n_epochs + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs_range, history_dict["loss"], label="Train Loss (MSE — TB 5-Fold)", color="#2563eb", linewidth=2)
    if "val_loss" in history_dict:
        ax1.plot(epochs_range, history_dict["val_loss"], label="Validation Loss (MSE — TB 5-Fold)", color="#dc2626", linestyle="--", linewidth=2)
    ax1.set_title("Quá Trình Giảm Mất Mát (MSE vs Epochs)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Squared Error (MSE)")
    ax1.legend()
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(epochs_range, history_dict["mae"], label="Train MAE (TB 5-Fold, $1k)", color="#16a34a", linewidth=2)
    if "val_mae" in history_dict:
        ax2.plot(epochs_range, history_dict["val_mae"], label="Validation MAE (TB 5-Fold, $1k)", color="#d97706", linestyle="--", linewidth=2)
    ax2.set_title("Sai Số Tuyệt Đối Trung Bình (MAE vs Epochs)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean Absolute Error ($1,000 USD)")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle(
        f"Model 01: Đường Cong Học Tập MLP PyTorch ({n_epochs} Epochs — Trung Bình 5-Fold CV, Không Chạm Tập Test)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    out_p = IMAGES_DIR / filename
    plt.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def plot_actual_vs_predicted_grid(
    results_dict: dict,
    y_test: np.ndarray,
    filename: str = "model_02_actual_vs_predicted.png",
) -> Path:
    """Vẽ lưới biểu đồ 2x2 đối chiếu Giá Thực Tế vs Dự Đoán kèm đủ 5 độ đo cho 4 mô hình."""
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

        ax.scatter(y_test, y_pred, color=colors[idx % len(colors)], alpha=0.68, edgecolors="k", s=42, label="Mẫu kiểm thử")
        ax.plot([min_val, max_val], [min_val, max_val], color="#dc2626", linestyle="--", linewidth=1.8, label="Đường lý tưởng (y = ŷ)")

        ax.set_title(
            f"{name}\n"
            f"R² = {metrics['R2']:.4f} | MSE = {metrics['MSE']:.2f} | RMSE = {metrics['RMSE']:.2f}\n"
            f"MAE = {metrics['MAE']:.2f} | MAPE = {metrics['MAPE (%)']:.2f}%",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Giá Thực Tế ($1,000 USD)")
        ax.set_ylabel("Giá Dự Đoán ($1,000 USD)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5)

    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("Model 02: Đối Soát Giá Thực Tế vs Dự Đoán Trên Tập Test (5 Độ Đo)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    output_path = IMAGES_DIR / filename
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_residuals_grid(
    results_dict: dict,
    y_test: np.ndarray,
    filename: str = "model_03_residuals.png",
) -> Path:
    """Vẽ lưới biểu đồ phần dư (e = y - y_hat vs y_hat) cho 4 mô hình."""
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
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Giá Dự Đoán ŷ ($1,000 USD)")
        ax.set_ylabel("Phần Dư e = y - ŷ ($1,000 USD)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5)

    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("Model 03: Phân Tích Phân Phối Phần Dư Sai Số Trên Tập Test", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_p = IMAGES_DIR / filename
    plt.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def plot_performance_comparison(
    eval_df: pd.DataFrame,
    filename: str = "model_04_performance_comparison.png",
) -> Path:
    """Vẽ biểu đồ cột so sánh trực diện 5 độ đo (R², RMSE, MAE, MSE, MAPE %) giữa 4 mô hình."""
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.8))
    short_names = [
        m.replace("Multilayer Perceptron (PyTorch)", "MLP\n(PyTorch)")
         .replace(" (Scratch Nhóm 3)", "\n(Scratch)")
        for m in eval_df["Mô hình"].tolist()
    ]
    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"][: len(short_names)]

    mape_numeric = [float(str(v).replace("%", "")) for v in eval_df["MAPE (%)"]]
    specs = [
        ("R² Score (Cao hơn tốt hơn)", eval_df["R2"].tolist(), "{:.4f}"),
        ("RMSE - $1000s (Thấp hơn tốt hơn)", eval_df["RMSE ($1000s)"].tolist(), "{:.2f}"),
        ("MAE - $1000s (Thấp hơn tốt hơn)", eval_df["MAE ($1000s)"].tolist(), "{:.2f}"),
        ("MSE (Thấp hơn tốt hơn)", eval_df["MSE"].tolist(), "{:.2f}"),
        ("MAPE % (Thấp hơn tốt hơn)", mape_numeric, "{:.2f}%"),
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
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.suptitle("Model 04: So Sánh 5 Độ Đo Hiệu Năng Của 4 Mô Hình Trên Tập Kiểm Thử Độc Lập", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_p = IMAGES_DIR / filename
    plt.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def export_model_metadata(eval_df: pd.DataFrame, top_features: list, output_dir: Path = SAVED_MODELS_DIR) -> Path:
    """
    Chọn tự động mô hình tốt nhất (R2 cao nhất, ưu tiên RMSE thấp hơn nếu hòa),
    copy đúng mô hình Scratch dẫn đầu sang best_model.joblib và xuất metadata.json.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sorted_df = eval_df.sort_values(by=["R2", "RMSE ($1000s)"], ascending=[False, True]).reset_index(drop=True)
    records = sorted_df.to_dict(orient="records")
    best_row = records[0] if records else {}
    best_name = str(best_row.get("Mô hình", "Multilayer Perceptron (PyTorch)"))
    best_model_file = MODEL_FILE_MAP.get(best_name, "mlp_house_price.pt")

    # Tự động xác định mô hình Scratch cao nhất trong bảng xếp hạng để copy sang best_model.joblib
    scratch_rows = [r for r in records if "Scratch" in str(r.get("Mô hình", ""))]
    best_scratch_name = str(scratch_rows[0]["Mô hình"]) if scratch_rows else "Random Forest (Scratch Nhóm 3)"
    best_scratch_src_name = MODEL_FILE_MAP.get(best_scratch_name, "random_forest.joblib")
    best_scratch_src = out_dir / best_scratch_src_name
    if best_scratch_src.exists():
        shutil.copyfile(best_scratch_src, out_dir / "best_model.joblib")

    metadata = {
        "project_name": "Practice 4: Predicting House Prices (PyTorch MLP & Scratch Regressors) — Group 3",
        "team": "Nhóm 3 — ĐH Giao thông Vận tải TP.HCM (UTH)",
        "framework": "PyTorch + NumPy Scratch",
        "created_at": datetime.now().isoformat(),
        "selection_criterion": "Chọn tự động theo R2 cao nhất trên tập Test (ưu tiên RMSE thấp hơn nếu hòa)",
        "best_model": best_name,
        "best_model_file": best_model_file,
        "mlp_model_file": "mlp_house_price.pt",
        "best_scratch_model": best_scratch_name,
        "best_scratch_model_file": "best_model.joblib",
        "preprocessor_file": "preprocessor.joblib",
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "test_metrics": best_row,
        "models_comparison": records,
        "top_features": top_features,
    }
    meta_path = out_dir / METADATA_JSON.name
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return meta_path
