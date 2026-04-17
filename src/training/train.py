from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "xgboost is not installed. Run: pip install xgboost"
    ) from exc


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "raw" / "train_transaction.csv"
MODELS_DIR = BASE_DIR / "models"

TARGET_COL = "isFraud"
DROP_COLS = ["TransactionID"]


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    return pd.read_csv(csv_path)


def build_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    feature_cols = [c for c in df.columns if c not in DROP_COLS + [TARGET_COL]]

    categorical_cols = df[feature_cols].select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    return feature_cols, categorical_cols, numeric_cols


def build_pipeline(categorical_cols: list[str], numeric_cols: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=-999)),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def main() -> None:
    print("Loading data...")
    df = load_data(DATA_PATH)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

    feature_cols, categorical_cols, numeric_cols = build_feature_lists(df)

    X = df[feature_cols]
    y = df[TARGET_COL]

    print(f"Total rows: {len(df):,}")
    print(f"Total features: {len(feature_cols)}")
    print(f"Categorical features: {len(categorical_cols)}")
    print(f"Numeric features: {len(numeric_cols)}")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("Building pipeline...")
    pipeline = build_pipeline(categorical_cols, numeric_cols)

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred_proba = pipeline.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(y_val, y_pred_proba)
    pr_auc = average_precision_score(y_val, y_pred_proba)

    print(f"Validation ROC-AUC: {roc_auc:.4f}")
    print(f"Validation PR-AUC:  {pr_auc:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "baseline_pipeline.joblib"
    metrics_path = MODELS_DIR / "baseline_metrics.json"
    features_path = MODELS_DIR / "feature_columns.json"

    print("Saving artifacts...")
    joblib.dump(pipeline, model_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "n_features": len(feature_cols),
                "categorical_features": categorical_cols,
                "numeric_features": numeric_cols,
            },
            f,
            indent=2,
        )

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved feature list to: {features_path}")


if __name__ == "__main__":
    main()