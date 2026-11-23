"""
Module đánh giá độc lập trên tập Test (Hold-out), chọn mô hình tốt nhất tự động
và vẽ 4 biểu đồ đánh giá cho Practice 2.
"""
import json
from datetime import datetime
from pathlib import Path
import sys
from typing import Dict, Any, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import joblib

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def evaluate_holdout_test(
    pipelines: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test_log: pd.Series,
    y_test_raw: np.ndarray
) -> pd.DataFrame:
    """Đánh giá các mô hình trên tập Test sau khi đổi ngược np.expm1 về đơn vị tiền INR."""
    records = []
    y_true_raw = np.asarray(y_test_raw, dtype=np.float64)

    for name, pipe in pipelines.items():
        y_pred_log = pipe.predict(X_test)
        pred_clipped = np.clip(y_pred_log, -10.0, 15.0)
        y_pred_raw = np.clip(np.expm1(pred_clipped), 0.0, None)

        r2_real = r2_score(y_true_raw, y_pred_raw)
        mse_val = mean_squared_error(y_true_raw, y_pred_raw)
        rmse_val = np.sqrt(mse_val)
        mae_val = mean_absolute_error(y_true_raw, y_pred_raw)

        # Chốt kiểm tránh chia cho 0 khi tính sai số phần trăm MAPE
        non_zero = y_true_raw != 0
        mape_val = (
            float(np.mean(np.abs((y_true_raw[non_zero] - y_pred_raw[non_zero]) / y_true_raw[non_zero])) * 100.0)
            if np.any(non_zero)
            else 0.0
        )

        records.append({
            "Mô hình": name,
            "R2": round(float(r2_real), 4),
            "RMSE (INR)": round(float(rmse_val), 2),
            "MAE (INR)": round(float(mae_val), 2),
            "MSE": round(float(mse_val), 2),
            "MAPE (%)": round(float(mape_val), 2)
        })

    return pd.DataFrame(records)


def select_best_model(eval_df: pd.DataFrame) -> pd.Series:
    """Chọn tự động mô hình tốt nhất theo R2 cao nhất (ưu tiên RMSE thấp nhất nếu hòa)."""
    ranked = eval_df.sort_values(by=["R2", "RMSE (INR)"], ascending=[False, True])
    return ranked.iloc[0]


def extract_feature_importances(
    pipeline: Pipeline,
    top_n: int = 15
) -> pd.DataFrame:
    """Trích xuất Top N đặc trưng ảnh hưởng mạnh nhất từ mô hình tốt nhất."""
    regressor = pipeline.named_steps.get("regressor", pipeline)
    preprocessor = pipeline.named_steps.get("preprocessor", None)

    if hasattr(regressor, "feature_importances_") and regressor.feature_importances_ is not None:
        importances = np.asarray(regressor.feature_importances_, dtype=np.float64)
    elif hasattr(regressor, "coef_") and regressor.coef_ is not None:
        importances = np.abs(np.asarray(regressor.coef_, dtype=np.float64))
        total = np.sum(importances)
        if total > 0:
            importances = importances / total
    else:
        return pd.DataFrame(columns=["Đặc trưng", "Tầm quan trọng"])

    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        feature_names = preprocessor.get_feature_names_out()
    else:
        feature_names = [f"Feature_{i}" for i in range(len(importances))]

    df_imp = pd.DataFrame({
        "Đặc trưng": feature_names,
        "Tầm quan trọng": np.round(importances, 4)
    }).sort_values("Tầm quan trọng", ascending=False).reset_index(drop=True)

    return df_imp.head(top_n)


def export_evaluation_artifacts(*args, **kwargs) -> Path:
    """Đóng gói mô hình tốt nhất vào best_model.joblib và xuất tệp metadata.json."""
    best_name = kwargs.get("model_name", kwargs.get("best_name", None))
    metrics_data = kwargs.get("metrics_dict", kwargs.get("metrics_df", None))
    top_features_df = kwargs.get("top_features", None)
    output_dir = kwargs.get("output_dir", None)
    models_comp_raw = kwargs.get("models_comparison", None)
    best_pipeline = kwargs.get("best_pipeline", kwargs.get("pipeline", kwargs.get("best_model", None)))

    if args:
        if len(args) >= 1 and best_name is None:
            best_name = args[0]
        if len(args) == 4 and output_dir is None:
            metrics_data = metrics_data or args[1]
            top_features_df = top_features_df or args[2]
            output_dir = args[3]
        elif len(args) >= 5:
            best_pipeline = best_pipeline or args[1]
            metrics_data = metrics_data or args[2]
            top_features_df = top_features_df or args[3]
            output_dir = output_dir or args[4]

    out_p = Path(output_dir) if output_dir else BASE_DIR / "models" / "saved_models"
    out_p.mkdir(parents=True, exist_ok=True)

    if best_pipeline is not None:
        joblib.dump(best_pipeline, out_p / "best_model.joblib")

    if models_comp_raw is not None:
        models_comp = models_comp_raw.to_dict(orient="records") if hasattr(models_comp_raw, "to_dict") else models_comp_raw
    elif metrics_data is not None:
        if hasattr(metrics_data, "to_dict"):
            models_comp = metrics_data.to_dict(orient="records")
        elif isinstance(metrics_data, list):
            models_comp = metrics_data
        else:
            models_comp = [metrics_data]
    else:
        models_comp = []

    if hasattr(top_features_df, "to_dict"):
        top_feats = top_features_df.to_dict(orient="records")
    elif isinstance(top_features_df, list):
        top_feats = top_features_df
    else:
        top_feats = [top_features_df] if top_features_df is not None else []

    # Chọn bản ghi chỉ số của đúng mô hình thắng cuộc (không gán cứng tên mô hình)
    best_metrics = metrics_data if isinstance(metrics_data, dict) else {}
    if not best_metrics and models_comp and isinstance(models_comp, list):
        matched = [
            m for m in models_comp
            if isinstance(m, dict) and best_name and str(m.get("Mô hình", "")) in str(best_name)
        ]
        if matched:
            best_metrics = matched[0]
        else:
            best_metrics = max(models_comp, key=lambda m: float(m.get("R2", -1e9)))

    metadata = {
        "project_name": "Practice 2: Predicting Product Sales — Group 3",
        "team": "Nhóm 3",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_model": str(best_name),
        "test_metrics": best_metrics,
        "models_comparison": models_comp,
        "top_features": top_feats
    }

    meta_path = out_p / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return meta_path


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Mô hình tốt nhất",
    save_path: Optional[Union[str, Path]] = None,
    max_points: Optional[int] = None,
    **kwargs
):
    """Vẽ biểu đồ đối chiếu Doanh số Thực tế vs Dự đoán kèm đường chuẩn y = ŷ."""
    plt.figure(figsize=(7, 5))
    y_t = y_true[:max_points] if max_points else y_true
    y_p = y_pred[:max_points] if max_points else y_pred
    plt.scatter(y_t, y_p, alpha=0.3, color="#2563eb", s=18, label="Mẫu kiểm tra")
    max_val = min(max(float(np.max(y_t)), float(np.max(y_p))), 3000)
    plt.plot([0, max_val], [0, max_val], color="#dc2626", linestyle="--", linewidth=1.8, label="Đường lý tưởng (y = ŷ)")
    plt.xlabel("Doanh số thực tế (INR)", fontsize=11)
    plt.ylabel("Doanh số dự đoán (INR)", fontsize=11)
    plt.title(f"Thực tế vs Dự đoán — {model_name}", fontsize=12, fontweight="bold")
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Mô hình tốt nhất",
    save_path: Optional[Union[str, Path]] = None,
    max_points: Optional[int] = None,
    **kwargs
):
    """Vẽ biểu đồ phần dư (e = y - ŷ) để kiểm tra mức độ sai lệch theo dải giá trị."""
    y_t = y_true[:max_points] if max_points else y_true
    y_p = y_pred[:max_points] if max_points else y_pred
    residuals = y_t - y_p
    plt.figure(figsize=(7, 5))
    plt.scatter(y_p, residuals, alpha=0.3, color="#059669", s=18)
    plt.axhline(0, color="#dc2626", linestyle="--", linewidth=1.8)
    plt.xlabel("Doanh số dự đoán (INR)", fontsize=11)
    plt.ylabel("Phần dư sai số e = y - ŷ (INR)", fontsize=11)
    plt.title(f"Biểu đồ phần dư (Residual Plot) — {model_name}", fontsize=12, fontweight="bold")
    plt.xlim(0, min(float(np.max(y_p)), 3000))
    plt.ylim(-1500, 1500)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_performance_comparison(
    metrics_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    **kwargs
):
    """Vẽ biểu đồ cột so sánh R², RMSE, MAE và MAPE (%) giữa 3 mô hình."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    models = metrics_df["Mô hình"].tolist()
    short_names = [m.replace(" Regressor", "").replace(" Regression", "") for m in models]
    colors = ["#2563eb", "#059669", "#d97706"]

    specs = [
        ("R2", "R² (Càng cao càng tốt)", "Hệ số xác định R²", "{:.4f}"),
        ("RMSE (INR)", "RMSE (INR - Càng thấp càng tốt)", "Sai số RMSE (INR)", "{:.2f}"),
        ("MAE (INR)", "MAE (INR - Càng thấp càng tốt)", "Sai số MAE (INR)", "{:.2f}"),
        ("MAPE (%)", "MAPE (% - Càng thấp càng tốt)", "Sai số MAPE (%)", "{:.2f}%"),
    ]

    for ax, (col, title, ylabel, fmt) in zip(axes, specs):
        vals = metrics_df[col].tolist()
        ax.bar(short_names, vals, color=colors[:len(vals)], width=0.55)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        max_v = max(max(vals), 0.01)
        min_v = min(min(vals), 0.0)
        ax.set_ylim(min_v * 1.15 if min_v < 0 else 0, max_v * 1.18)
        pad = max_v * 0.03
        for i, v in enumerate(vals):
            y_pos = v + pad if v >= 0 else v - pad * 2.5
            ax.text(i, y_pos, fmt.format(v), ha="center", fontweight="bold", fontsize=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_feature_importances(
    top_features_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    top_n: Optional[int] = None,
    model_name: str = "Mô hình tốt nhất",
    **kwargs
):
    """Vẽ biểu đồ thanh ngang Top N đặc trưng ảnh hưởng mạnh nhất đến doanh số."""
    plt.figure(figsize=(9, 5.5))
    df = top_features_df.head(top_n) if top_n else top_features_df
    df_sorted = df.sort_values("Tầm quan trọng", ascending=True)
    clean_labels = [c.replace("cat__", "").replace("num__", "") for c in df_sorted["Đặc trưng"]]
    plt.barh(clean_labels, df_sorted["Tầm quan trọng"], color="#1d4ed8", height=0.65)
    plt.xlabel("Mức độ đóng góp tương đối", fontsize=11)
    plt.title(f"Top {len(df_sorted)} Đặc Trưng Ảnh Hưởng Mạnh Nhất ({model_name})", fontsize=12, fontweight="bold")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()
