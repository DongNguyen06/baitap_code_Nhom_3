"""
Module: model_training.py
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Mục tiêu:
- Điều phối kiểm định chéo 5-Fold CV đủ 5 độ đo (R2, RMSE, MAE, MSE, MAPE) cho cả 4 mô hình
  (MLP PyTorch + 3 mô hình Scratch), khớp StandardScaler độc lập bên trong từng fold.
- Dò siêu tham số (GridSearchCV) cho cả 4 mô hình trên tập Train, đánh giá lại 5-Fold CV
  và vẽ Learning Curve MLP trung bình 5-Fold CV trên Train (tuyệt đối không chạm Test).
"""
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional
import joblib
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import RANDOM_STATE, SAVED_MODELS_DIR
from models.algorithms import (
    DecisionTreeRegressorScratch,
    LinearRegressionScratch,
    MLPRegressorPyTorch,
    RandomForestRegressorScratch,
    build_mlp_network,
    load_pytorch_mlp,
    save_pytorch_mlp,
)

MODEL_FILE_MAP = {
    "Multilayer Perceptron (PyTorch)": "mlp_house_price.pt",
    "Random Forest (Scratch Nhóm 3)": "random_forest.joblib",
    "Decision Tree (Scratch Nhóm 3)": "decision_tree.joblib",
    "Linear Regression (Scratch Nhóm 3)": "linear_regression.joblib",
}


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Tính đồng bộ 5 độ đo hồi quy trên thang giá thực ($1,000 USD)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    non_zero = yt != 0
    mape = float(np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100.0)
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MSE": mse, "MAPE": mape}


def get_default_models() -> Dict[str, BaseEstimator]:
    """Khởi tạo 4 mô hình với siêu tham số mặc định (MLP theo đúng kiến trúc gốc của đề bài)."""
    return {
        "Multilayer Perceptron (PyTorch)": MLPRegressorPyTorch(
            hidden_layers=(32, 16),
            learning_rate=0.001,
            epochs=100,
            batch_size=32,
            weight_decay=0.0,
            random_state=RANDOM_STATE,
        ),
        "Random Forest (Scratch Nhóm 3)": RandomForestRegressorScratch(
            n_estimators=50,
            max_depth=6,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree (Scratch Nhóm 3)": DecisionTreeRegressorScratch(
            max_depth=5,
            random_state=RANDOM_STATE,
        ),
        "Linear Regression (Scratch Nhóm 3)": LinearRegressionScratch(
            l2=1e-4,
        ),
    }


def get_default_param_grids() -> Dict[str, Dict[str, list]]:
    """Lưới siêu tham số đem dò bằng GridSearchCV cho cả 4 mô hình (chạy trong Pipeline có StandardScaler)."""
    return {
        "Multilayer Perceptron (PyTorch)": {
            "regressor__hidden_layers": [(32, 16), (64, 32)],
            "regressor__learning_rate": [0.003, 0.01],
            "regressor__batch_size": [16, 32],
            "regressor__epochs": [150, 200],
            "regressor__weight_decay": [0.01, 0.1],
        },
        "Random Forest (Scratch Nhóm 3)": {
            "regressor__n_estimators": [50, 80],
            "regressor__max_depth": [6, 8, 10],
            "regressor__max_features": ["sqrt", 0.7],
            "regressor__min_samples_leaf": [2, 5],
        },
        "Decision Tree (Scratch Nhóm 3)": {
            "regressor__max_depth": [4, 5, 6, 8],
            "regressor__min_samples_split": [5, 10],
            "regressor__min_samples_leaf": [2, 5],
        },
        "Linear Regression (Scratch Nhóm 3)": {
            "regressor__l2": [1e-4, 1e-2, 0.1, 1.0, 5.0, 10.0],
        },
    }


def evaluate_cv_models(
    models: Dict[str, BaseEstimator],
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    cv: int = 5,
    random_state: int = RANDOM_STATE,
    logger: Optional[Any] = None,
    stage_label: str = "mặc định",
) -> list:
    """
    Đánh giá kiểm định chéo K-Fold CV đủ 5 độ đo cho danh sách mô hình.
    StandardScaler được fit mới bên trong từng fold để chống rò rỉ dữ liệu.
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    X_arr = np.asarray(X_train_raw, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64).ravel()

    results = []
    total_models = len(models)
    for idx, (name, est) in enumerate(models.items(), start=1):
        if logger is not None:
            logger.info(f"  [{idx}/{total_models}] {cv}-Fold CV {stage_label}: {name}...")
        t0 = time.perf_counter()
        fold_metrics = []
        for tr_idx, va_idx in kf.split(X_arr):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("regressor", clone(est)),
            ])
            pipe.fit(X_arr[tr_idx], y_arr[tr_idx])
            y_pred = pipe.predict(X_arr[va_idx])
            fold_metrics.append(compute_regression_metrics(y_arr[va_idx], y_pred))

        elapsed = round(time.perf_counter() - t0, 2)
        row = {
            "Mô hình": name,
            "CV R2": round(float(np.mean([m["R2"] for m in fold_metrics])), 4),
            "CV R2 Std": round(float(np.std([m["R2"] for m in fold_metrics])), 4),
            "CV RMSE ($1000s)": round(float(np.mean([m["RMSE"] for m in fold_metrics])), 4),
            "CV MAE ($1000s)": round(float(np.mean([m["MAE"] for m in fold_metrics])), 4),
            "CV MSE": round(float(np.mean([m["MSE"] for m in fold_metrics])), 4),
            "CV MAPE (%)": round(float(np.mean([m["MAPE"] for m in fold_metrics])), 2),
            "CV Time (s)": elapsed,
        }
        results.append(row)
        if logger is not None:
            logger.info(
                f"        -> Xong ({elapsed:.2f}s) | CV R²={row['CV R2']:.4f} (±{row['CV R2 Std']:.4f}) "
                f"| RMSE={row['CV RMSE ($1000s)']:.4f} | MAE={row['CV MAE ($1000s)']:.4f} "
                f"| MSE={row['CV MSE']:.4f} | MAPE={row['CV MAPE (%)']:.2f}%"
            )

    results.sort(key=lambda r: r["CV R2"], reverse=True)
    return results


def tune_and_train_all_models(
    X_train_raw: np.ndarray,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    cv: int = 5,
    random_state: int = RANDOM_STATE,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Thực thi trọn gói bước dò siêu tham số + đánh giá lại 5-Fold CV + huấn luyện chính thức 100% Train:
    1. GridSearchCV (5-Fold CV với StandardScaler nằm trong Pipeline) tìm bộ siêu tham số tối ưu cho cả 4 mô hình.
    2. Đánh giá lại cả 4 mô hình sau tinh chỉnh trên cùng mặt bằng 5-Fold CV (đủ 5 độ đo).
    3. Thu thập Learning Curve của MLP PyTorch tối ưu bằng trung bình 5-Fold CV trên Train (không chạm Test).
    4. Huấn luyện chính thức 4 mô hình tối ưu trên 100% tập Train (X_train_scaled) và lưu vào models/saved_models/.
    """
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_raw = np.asarray(X_train_raw, dtype=np.float64)
    X_scl = np.asarray(X_train_scaled, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64).ravel()

    base_models = get_default_models()
    param_grids = get_default_param_grids()
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    tuned_estimators: Dict[str, BaseEstimator] = {}
    best_params_by_model: Dict[str, Dict[str, Any]] = {}
    tuning_times: Dict[str, float] = {}

    # 1. Dò siêu tham số (GridSearchCV) cho cả 4 mô hình trên tập Train
    total_combos = sum(int(np.prod([len(v) for v in g.values()])) for g in param_grids.values())
    if logger is not None:
        logger.info(
            f"▶ BẮT ĐẦU: Mục 2 — Dò lưới GridSearchCV ({total_combos} tổ hợp x {cv} fold = {total_combos * cv} lượt fit)"
        )
    total_models = len(base_models)
    for idx, (name, est) in enumerate(base_models.items(), start=1):
        n_combos = int(np.prod([len(v) for v in param_grids[name].values()]))
        if logger is not None:
            logger.info(
                f"  [{idx}/{total_models}] Đang dò lưới: {name} ({n_combos} tổ hợp x {cv} fold = {n_combos * cv} lượt)..."
            )
        t0 = time.perf_counter()
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", clone(est)),
        ])
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grids[name],
            cv=kf,
            scoring="r2",
            n_jobs=1,
            refit=False,
            verbose=2,
        )
        gs.fit(X_raw, y_arr)
        clean_best = {k.replace("regressor__", ""): v for k, v in gs.best_params_.items()}
        tuned_estimators[name] = clone(est).set_params(**clean_best)
        best_params_by_model[name] = clean_best
        tuning_times[name] = round(time.perf_counter() - t0, 2)
        if logger is not None:
            logger.info(
                f"        -> Xong ({tuning_times[name]:.2f}s) | Best CV R²={gs.best_score_:.4f} | Params={clean_best}"
            )

    # 2. Chấm lại 5-Fold CV đủ 5 độ đo trên cùng mặt bằng Train với Mục 1
    if logger is not None:
        logger.info(f"▶ BẮT ĐẦU: Mục 3 — Kiểm định lại {cv}-Fold CV sau tối ưu trên tập Train (đủ 5 độ đo)")
    cv_tuned_list = evaluate_cv_models(
        tuned_estimators,
        X_raw,
        y_arr,
        cv=cv,
        random_state=random_state,
        logger=logger,
        stage_label="sau tối ưu",
    )
    cv_tuned_map = {r["Mô hình"]: r for r in cv_tuned_list}

    # 3. Thu thập lịch sử hội tụ (Learning Curve) trung bình 5-Fold CV của MLP PyTorch tối ưu (khớp 100% Mục 3)
    mlp_template = tuned_estimators["Multilayer Perceptron (PyTorch)"]
    if logger is not None:
        logger.info(
            f"▶ BẮT ĐẦU: Mục 4 — Tiến trình hội tụ MLP PyTorch ({mlp_template.epochs} Epochs — "
            f"Trung bình {cv}-Fold CV trên {len(y_arr)} mẫu Train, không chạm Test)"
        )
    fold_histories = []
    for tr_idx, va_idx in kf.split(X_raw):
        fold_scaler = StandardScaler()
        X_f_tr = fold_scaler.fit_transform(X_raw[tr_idx])
        X_f_va = fold_scaler.transform(X_raw[va_idx])
        mlp_fold = clone(mlp_template)
        mlp_fold.fit(X_f_tr, y_arr[tr_idx], X_val=X_f_va, y_val=y_arr[va_idx])
        fold_histories.append(mlp_fold.history_)

    mlp_history = {
        "loss": np.mean([h["loss"] for h in fold_histories], axis=0).tolist(),
        "val_loss": np.mean([h["val_loss"] for h in fold_histories], axis=0).tolist(),
        "mae": np.mean([h["mae"] for h in fold_histories], axis=0).tolist(),
        "val_mae": np.mean([h["val_mae"] for h in fold_histories], axis=0).tolist(),
    }

    total_ep = len(mlp_history["loss"])
    milestone_epochs = [1] + list(range(20, total_ep + 1, 20))
    if total_ep not in milestone_epochs:
        milestone_epochs.append(total_ep)
    history_milestones = []
    for ep in milestone_epochs:
        i = ep - 1
        row_ms = {
            "Epoch": ep,
            "Train MSE": round(float(mlp_history["loss"][i]), 4),
            "Val MSE": round(float(mlp_history["val_loss"][i]), 4),
            "Train MAE ($1000s)": round(float(mlp_history["mae"][i]), 4),
            "Val MAE ($1000s)": round(float(mlp_history["val_mae"][i]), 4),
        }
        history_milestones.append(row_ms)
        if logger is not None:
            logger.info(
                f"  Epoch {ep:3d}/{total_ep} | Train MSE={row_ms['Train MSE']:8.4f} | "
                f"Val MSE={row_ms['Val MSE']:8.4f} | Train MAE={row_ms['Train MAE ($1000s)']:7.4f} | "
                f"Val MAE={row_ms['Val MAE ($1000s)']:7.4f}"
            )

    # 4. Huấn luyện chính thức 4 mô hình tối ưu trên 100% tập Train đã chuẩn hóa và lưu hiện vật
    grid_search_summary = []
    trained_models: Dict[str, BaseEstimator] = {}
    ordered_names = [r["Mô hình"] for r in cv_tuned_list]
    if logger is not None:
        logger.info(
            f"▶ BẮT ĐẦU: Mục 5 — Huấn luyện chính thức 100% Train ({len(y_arr)} mẫu) & Lưu {len(ordered_names)} mô hình"
        )

    for idx, name in enumerate(ordered_names, start=1):
        est_final = clone(tuned_estimators[name])
        t0 = time.perf_counter()
        est_final.fit(X_scl, y_arr)
        final_fit_sec = round(time.perf_counter() - t0, 3)

        saved_name = MODEL_FILE_MAP[name]
        save_path = SAVED_MODELS_DIR / saved_name
        if isinstance(est_final, MLPRegressorPyTorch):
            save_pytorch_mlp(est_final, save_path)
        else:
            joblib.dump(est_final, save_path)

        if logger is not None:
            logger.info(f"  [{idx}/{len(ordered_names)}] Đã lưu {name:<36} -> {saved_name} ({final_fit_sec:.3f}s)")

        trained_models[name] = est_final
        cv_r = cv_tuned_map[name]
        serializable_params = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in best_params_by_model[name].items()
        }
        grid_search_summary.append({
            "Mô hình": name,
            "Siêu tham số tối ưu": serializable_params,
            "Best CV R2": cv_r["CV R2"],
            "Best CV R2 Std": cv_r["CV R2 Std"],
            "Best CV RMSE ($1000s)": cv_r["CV RMSE ($1000s)"],
            "Best CV MAE ($1000s)": cv_r["CV MAE ($1000s)"],
            "Best CV MSE": cv_r["CV MSE"],
            "Best CV MAPE (%)": cv_r["CV MAPE (%)"],
            "Tuning Time (s)": tuning_times[name],
            "Final Fit Time (s)": final_fit_sec,
            "File Lưu Trữ": saved_name,
        })

    mlp_final = trained_models["Multilayer Perceptron (PyTorch)"]
    return {
        "grid_search_summary": grid_search_summary,
        "mlp_model": mlp_final,
        "mlp_history": mlp_history,
        "mlp_history_milestones": history_milestones,
        "mlp_learning_curve_mode": f"{cv}-Fold CV average",
        "mlp_best_params": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in best_params_by_model["Multilayer Perceptron (PyTorch)"].items()
        },
        "mlp_architecture": mlp_final.architecture_str(),
        "mlp_total_params": mlp_final.count_params(),
    }
