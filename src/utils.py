import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(data_path: str) -> pd.DataFrame:
    """Load network traffic CSV."""
    return pd.read_csv(data_path)


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split to preserve anomaly class ratio."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def fit_transform_preprocess(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numerical_cols: list[str],
    categorical_cols: list[str],
):
    """Fit imputer, encoder, and scaler on training data only to prevent data leakage."""
    X_tr = X_train.copy()
    X_te = X_test.copy()

    # Drop raw IP strings before numeric scaling (IP subnets can be added as features if needed)
    drop_cols = [c for c in ["SourceIP", "DestinationIP"] if c in X_tr.columns]
    if drop_cols:
        X_tr = X_tr.drop(columns=drop_cols)
        X_te = X_te.drop(columns=drop_cols)

    num_cols = [c for c in numerical_cols if c in X_tr.columns]
    cat_cols = [c for c in categorical_cols if c in X_tr.columns]

    imputer = SimpleImputer(strategy="median")
    X_tr[num_cols] = imputer.fit_transform(X_tr[num_cols])
    X_te[num_cols] = imputer.transform(X_te[num_cols])

    scaler = StandardScaler()
    X_tr[num_cols] = scaler.fit_transform(X_tr[num_cols])
    X_te[num_cols] = scaler.transform(X_te[num_cols])

    if cat_cols:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        tr_enc = encoder.fit_transform(X_tr[cat_cols])
        te_enc = encoder.transform(X_te[cat_cols])
        enc_names = encoder.get_feature_names_out(cat_cols)

        X_tr = pd.concat(
            [X_tr.drop(columns=cat_cols).reset_index(drop=True), pd.DataFrame(tr_enc, columns=enc_names)],
            axis=1,
        )
        X_te = pd.concat(
            [X_te.drop(columns=cat_cols).reset_index(drop=True), pd.DataFrame(te_enc, columns=enc_names)],
            axis=1,
        )

    return X_tr, X_te
