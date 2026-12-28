import numpy as np
import pandas as pd


def add_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive per-flow network features without leaking dataset-level statistics."""
    out = df.copy()
    eps = 1e-6

    out["bytes_per_packet_sent"] = out["BytesSent"] / (out["PacketsSent"] + eps)
    out["bytes_per_packet_recv"] = out["BytesReceived"] / (out["PacketsReceived"] + eps)
    out["byte_ratio"] = out["BytesSent"] / (out["BytesReceived"] + 1.0)
    out["packet_ratio"] = out["PacketsSent"] / (out["PacketsReceived"] + 1.0)
    out["bytes_per_sec"] = (out["BytesSent"] + out["BytesReceived"]) / (out["Duration"] + eps)
    out["packets_per_sec"] = (out["PacketsSent"] + out["PacketsReceived"]) / (out["Duration"] + eps)
    out["is_well_known_dst_port"] = (out["DestinationPort"] < 1024).astype(int)

    # Replace any infs just in case
    out = out.replace([np.inf, -np.inf], 0.0)
    return out
