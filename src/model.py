import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src import config


def train_model(X_train, y_train, model_type: str = "random_forest"):
    """Train a class-balanced classifier for imbalanced network anomaly detection."""
    n_neg = int((y_train == 0).sum())
    n_pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = n_neg / n_pos

    if model_type == "svm":
        model = SVC(
            kernel=config.SVM_KERNEL,
            C=config.SVM_C,
            gamma=config.SVM_GAMMA,
            class_weight="balanced",
            probability=True,
            random_state=config.RANDOM_STATE,
        )
    elif model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_type == "xgboost":
        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Invalid model type: {model_type}")

    model.fit(X_train, y_train)
    return model


def predict(model, X_test):
    """Return binary predictions and positive-class probabilities."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    return y_pred, y_prob


def save_model(model, model_path: str):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)


def load_model(model_path: str):
    return joblib.load(model_path)
