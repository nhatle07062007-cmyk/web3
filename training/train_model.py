from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "health.csv"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "linear_regression.joblib"
ALT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "health_regression.joblib"

FEATURES = ["age", "bmi"]
TARGET = "chol"


def load_and_validate() -> pd.DataFrame:
    """Tải và kiểm tra tính hợp lệ của dữ liệu sức khỏe."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Missing values were found in required columns")

    return df


def build_pipeline() -> Pipeline:
    """Xây dựng Pipeline gồm SimpleImputer và LinearRegression."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", LinearRegression()),
    ])


def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series, cv_loo: bool = True) -> dict:
    """Tính toán các chỉ số đánh giá MAE, RMSE, R2 (in-sample và LOOCV)."""
    prediction = model.predict(X)
    metrics = {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "r2": float(r2_score(y, prediction)),
    }

    if cv_loo and len(X) <= 50:
        y_loo = cross_val_predict(build_pipeline(), X, y, cv=LeaveOneOut())
        metrics["mae_loo"] = float(mean_absolute_error(y, y_loo))
        metrics["rmse_loo"] = float(np.sqrt(mean_squared_error(y, y_loo)))
        metrics["r2_loo"] = float(r2_score(y, y_loo))

    return metrics


def main() -> None:
    print("=== BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH HỒI QUY SỨC KHỎE ===")
    df = load_and_validate()
    print(f"Tải thành công {len(df)} mẫu dữ liệu từ {DATA_PATH}")

    # Huấn luyện mô hình chính (TH3: 2 biến age + bmi)
    model_both = build_pipeline()
    model_both.fit(df[FEATURES], df[TARGET])
    metrics_both = evaluate_model(model_both, df[FEATURES], df[TARGET])

    # Huấn luyện thêm 2 mô hình đơn biến để so sánh và tham khảo (TH1: age, TH2: bmi)
    model_age = build_pipeline()
    model_age.fit(df[["age"]], df[TARGET])
    metrics_age = evaluate_model(model_age, df[["age"]], df[TARGET])

    model_bmi = build_pipeline()
    model_bmi.fit(df[["bmi"]], df[TARGET])
    metrics_bmi = evaluate_model(model_bmi, df[["bmi"]], df[TARGET])

    # Trích xuất hệ số phương trình
    reg_both = model_both.named_steps["regressor"]
    eq_both = f"chol = {reg_both.intercept_:.4f} + ({reg_both.coef_[0]:.4f} * age) + ({reg_both.coef_[1]:.4f} * bmi)"

    reg_age = model_age.named_steps["regressor"]
    eq_age = f"chol = {reg_age.intercept_:.4f} + ({reg_age.coef_[0]:.4f} * age)"

    reg_bmi = model_bmi.named_steps["regressor"]
    eq_bmi = f"chol = {reg_bmi.intercept_:.4f} + ({reg_bmi.coef_[0]:.4f} * bmi)"

    # Đóng gói artifact theo đúng quy chuẩn tài liệu hướng dẫn
    artifact = {
        "model": model_both,
        "feature_names": FEATURES,
        "target_name": TARGET,
        "metrics": metrics_both,
        "models_all": {
            "age": model_age,
            "bmi": model_bmi,
            "both": model_both,
        },
        "equations": {
            "age": eq_age,
            "bmi": eq_bmi,
            "both": eq_both,
        },
        "all_metrics": {
            "age": metrics_age,
            "bmi": metrics_bmi,
            "both": metrics_both,
        },
        "data_range": {
            "age_min": float(df["age"].min()),
            "age_max": float(df["age"].max()),
            "bmi_min": float(df["bmi"].min()),
            "bmi_max": float(df["bmi"].max()),
            "chol_min": float(df["chol"].min()),
            "chol_max": float(df["chol"].max()),
            "n_samples": int(len(df)),
        },
        "sklearn_version": sklearn.__version__,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)
    joblib.dump(artifact, ALT_MODEL_PATH, compress=3)

    print(f"\n[OK] Đã lưu artifact thành công vào:\n - {MODEL_PATH}\n - {ALT_MODEL_PATH}")
    print("\n--- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH CHÍNH (chol ~ age + bmi) ---")
    print(f"Phương trình : {eq_both}")
    for name, value in metrics_both.items():
        print(f"{name.upper():<10}: {value:.4f}")

    print("\n--- SO SÁNH CÁC MÔ HÌNH ---")
    print(f"TH1 (age)       : R2 = {metrics_age['r2']:.4f} | RMSE = {metrics_age['rmse']:.4f} | R2_LOO = {metrics_age.get('r2_loo', 0):.4f}")
    print(f"TH2 (bmi)       : R2 = {metrics_bmi['r2']:.4f} | RMSE = {metrics_bmi['rmse']:.4f} | R2_LOO = {metrics_bmi.get('r2_loo', 0):.4f}")
    print(f"TH3 (age + bmi) : R2 = {metrics_both['r2']:.4f} | RMSE = {metrics_both['rmse']:.4f} | R2_LOO = {metrics_both.get('r2_loo', 0):.4f}")


if __name__ == "__main__":
    main()
