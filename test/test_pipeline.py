import os
import pandas as pd
from src import features, model, utils


def test_generate_and_features():
    from src.generate_data import generate_network_traffic

    df = generate_network_traffic(n_samples=500, anomaly_ratio=0.1, seed=0)
    assert len(df) == 500
    assert set(["SourceIP", "DestinationIP", "Protocol", "IsAnomaly"]).issubset(df.columns)

    df_feat = features.add_flow_features(df)
    assert "bytes_per_packet_sent" in df_feat.columns
    assert not df_feat.isna().any().any()


def test_split_preprocess_and_train():
    from src.generate_data import generate_network_traffic
    from src import config

    df = features.add_flow_features(generate_network_traffic(n_samples=600, anomaly_ratio=0.1, seed=1))
    num_cols = config.NUMERICAL_COLS + [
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

    X_tr, X_te, y_tr, y_te = utils.split_data(X, y, test_size=0.2, random_state=42)
    X_tr_p, X_te_p = utils.fit_transform_preprocess(X_tr, X_te, num_cols, config.CATEGORICAL_COLS)

    clf = model.train_model(X_tr_p, y_tr, "random_forest")
    y_pred, y_prob = model.predict(clf, X_te_p)
    assert len(y_pred) == len(y_te)
    assert y_prob is not None and len(y_prob) == len(y_te)
