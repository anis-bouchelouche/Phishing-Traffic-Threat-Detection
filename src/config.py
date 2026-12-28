# Configuration for network anomaly detection pipeline

RAW_DATA_PATH = "data/raw/synthetic_network_traffic.csv"
PROCESSED_DATA_PATH = "data/processed/preprocessed_data.csv"
MODEL_PATH = "data/model/anomaly_detection_model.joblib"

NUMERICAL_COLS = [
    "SourcePort",
    "DestinationPort",
    "BytesSent",
    "BytesReceived",
    "PacketsSent",
    "PacketsReceived",
    "Duration",
]
CATEGORICAL_COLS = ["Protocol"]
TARGET_COL = "IsAnomaly"

TEST_SIZE = 0.2
RANDOM_STATE = 42
MODEL_TYPE = "random_forest"  # Options: 'random_forest', 'xgboost', 'svm'

SVM_KERNEL = "rbf"
SVM_C = 1.0
SVM_GAMMA = "scale"
