import os
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config, features, model, utils


def main():
    if not os.path.exists(config.RAW_DATA_PATH):
        raise FileNotFoundError(
            f"{config.RAW_DATA_PATH} not found. Run `python -m src.generate_data` first."
        )

    df = utils.load_data(config.RAW_DATA_PATH)
    df = features.add_flow_features(df)

    engineered_num_cols = config.NUMERICAL_COLS + [
        "bytes_per_packet_sent",
        "bytes_per_packet_recv",
        "byte_ratio",
        "packet_ratio",
        "bytes_per_sec",
        "packets_per_sec",
        "is_well_known_dst_port",
    ]

    X = df.drop(columns=[config.TARGET_COL])
    y = df[config.TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = utils.split_data(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    X_train_proc, X_test_proc = utils.fit_transform_preprocess(
        X_train, X_test, engineered_num_cols, config.CATEGORICAL_COLS
    )

    clf = model.train_model(X_train_proc, y_train, config.MODEL_TYPE)
    y_pred, y_prob = model.predict(clf, X_test_proc)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"Model: {config.MODEL_TYPE}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    if y_prob is not None:
        print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
        print(f"PR-AUC:    {average_precision_score(y_test, y_prob):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

    model.save_model(clf, config.MODEL_PATH)
    print(f"Saved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
