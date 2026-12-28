"""Generate a realistic synthetic network-flow dataset for anomaly detection."""

import os
import numpy as np
import pandas as pd


def generate_network_traffic(n_samples: int = 50000, anomaly_ratio: float = 0.05, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_anom = int(n_samples * anomaly_ratio)
    n_norm = n_samples - n_anom

    # Normal traffic: mix of HTTPS, HTTP, DNS, SSH, SMTP
    protocols_norm = rng.choice(["TCP", "UDP", "ICMP"], size=n_norm, p=[0.72, 0.25, 0.03])
    dst_ports_norm = rng.choice([80, 443, 53, 22, 25, 8080, 3306], size=n_norm, p=[0.22, 0.42, 0.20, 0.06, 0.03, 0.04, 0.03])
    src_ports_norm = rng.integers(1024, 65535, size=n_norm)
    duration_norm = rng.lognormal(mean=0.2, sigma=0.9, size=n_norm).clip(0.01, 120.0)
    pkt_sent_norm = rng.integers(3, 65, size=n_norm)
    pkt_recv_norm = (pkt_sent_norm * rng.uniform(0.7, 1.8, size=n_norm)).astype(int).clip(1, 200)
    bytes_sent_norm = (pkt_sent_norm * rng.normal(420, 140, size=n_norm)).clip(60, 120000)
    bytes_recv_norm = (pkt_recv_norm * rng.normal(680, 220, size=n_norm)).clip(60, 250000)

    # Anomalous traffic: 4 distinct attack/anomaly profiles with realistic variance
    n_each = n_anom // 4
    n_rem = n_anom - 3 * n_each
    sizes = [n_each, n_each, n_each, n_rem]

    # 1) SYN/UDP Flood
    p_flood = rng.choice(["TCP", "UDP", "ICMP"], size=sizes[0], p=[0.55, 0.35, 0.10])
    dp_flood = rng.choice([80, 443, 53, 8080], size=sizes[0])
    sp_flood = rng.integers(1024, 65535, size=sizes[0])
    dur_flood = rng.uniform(0.01, 1.5, size=sizes[0])
    ps_flood = rng.integers(80, 500, size=sizes[0])
    pr_flood = rng.integers(0, 12, size=sizes[0])
    bs_flood = ps_flood * rng.normal(64, 18, size=sizes[0]).clip(40, 150)
    br_flood = pr_flood * rng.normal(60, 20, size=sizes[0]).clip(0, 150)

    # 2) Port Scan
    p_scan = rng.choice(["TCP", "UDP"], size=sizes[1], p=[0.85, 0.15])
    dp_scan = rng.integers(1, 10000, size=sizes[1])
    sp_scan = rng.integers(30000, 65535, size=sizes[1])
    dur_scan = rng.uniform(0.005, 0.4, size=sizes[1])
    ps_scan = rng.integers(1, 6, size=sizes[1])
    pr_scan = rng.integers(0, 2, size=sizes[1])
    bs_scan = ps_scan * rng.normal(54, 12, size=sizes[1]).clip(40, 120)
    br_scan = pr_scan * rng.normal(54, 12, size=sizes[1]).clip(0, 120)

    # 3) Data Exfiltration
    p_exfil = rng.choice(["TCP", "UDP"], size=sizes[2], p=[0.90, 0.10])
    dp_exfil = rng.choice([443, 8443, 4444, 21, 9001], size=sizes[2])
    sp_exfil = rng.integers(1024, 65535, size=sizes[2])
    dur_exfil = rng.uniform(8.0, 180.0, size=sizes[2])
    ps_exfil = rng.integers(90, 400, size=sizes[2])
    pr_exfil = rng.integers(5, 40, size=sizes[2])
    bs_exfil = ps_exfil * rng.normal(1150, 220, size=sizes[2]).clip(400, 1500)
    br_exfil = pr_exfil * rng.normal(120, 45, size=sizes[2]).clip(40, 400)

    # 4) Brute Force / C2 Beacon (overlapping more with normal traffic)
    p_bf = rng.choice(["TCP"], size=sizes[3])
    dp_bf = rng.choice([22, 3389, 445, 443], size=sizes[3], p=[0.45, 0.25, 0.15, 0.15])
    sp_bf = rng.integers(1024, 65535, size=sizes[3])
    dur_bf = rng.uniform(0.2, 6.0, size=sizes[3])
    ps_bf = rng.integers(12, 45, size=sizes[3])
    pr_bf = rng.integers(8, 35, size=sizes[3])
    bs_bf = ps_bf * rng.normal(190, 55, size=sizes[3]).clip(60, 500)
    br_bf = pr_bf * rng.normal(210, 65, size=sizes[3]).clip(60, 600)

    def _ips(n: int, subnet_pool: list[str]) -> list[str]:
        prefixes = rng.choice(subnet_pool, size=n)
        hosts = rng.integers(2, 254, size=n)
        return [f"{p}.{h}" for p, h in zip(prefixes, hosts)]

    norm_src = _ips(n_norm, ["10.0.1", "10.0.2", "192.168.1", "172.16.0"])
    norm_dst = _ips(n_norm, ["10.0.10", "192.168.100", "203.0.113", "198.51.100"])

    anom_src = _ips(n_anom, ["185.220.101", "45.155.205", "10.0.2", "192.168.1"])
    anom_dst = _ips(n_anom, ["10.0.10", "192.168.100"])

    df_norm = pd.DataFrame({
        "SourceIP": norm_src,
        "DestinationIP": norm_dst,
        "SourcePort": src_ports_norm,
        "DestinationPort": dst_ports_norm,
        "Protocol": protocols_norm,
        "BytesSent": np.round(bytes_sent_norm, 2),
        "BytesReceived": np.round(bytes_recv_norm, 2),
        "PacketsSent": pkt_sent_norm,
        "PacketsReceived": pkt_recv_norm,
        "Duration": np.round(duration_norm, 4),
        "IsAnomaly": 0,
    })

    df_anom = pd.DataFrame({
        "SourceIP": anom_src,
        "DestinationIP": anom_dst,
        "SourcePort": np.concatenate([sp_flood, sp_scan, sp_exfil, sp_bf]),
        "DestinationPort": np.concatenate([dp_flood, dp_scan, dp_exfil, dp_bf]),
        "Protocol": np.concatenate([p_flood, p_scan, p_exfil, p_bf]),
        "BytesSent": np.round(np.concatenate([bs_flood, bs_scan, bs_exfil, bs_bf]), 2),
        "BytesReceived": np.round(np.concatenate([br_flood, br_scan, br_exfil, br_bf]), 2),
        "PacketsSent": np.concatenate([ps_flood, ps_scan, ps_exfil, ps_bf]),
        "PacketsReceived": np.concatenate([pr_flood, pr_scan, pr_exfil, pr_bf]),
        "Duration": np.round(np.concatenate([dur_flood, dur_scan, dur_exfil, dur_bf]), 4),
        "IsAnomaly": 1,
    })

    df = pd.concat([df_norm, df_anom], ignore_index=True)
    # Add ~0.3% label noise to avoid artificial 100% separability
    flip_idx = rng.choice(len(df), size=int(0.003 * len(df)), replace=False)
    df.loc[flip_idx, "IsAnomaly"] = 1 - df.loc[flip_idx, "IsAnomaly"]

    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    out_path = os.path.join("data", "raw", "synthetic_network_traffic.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = generate_network_traffic()
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df["IsAnomaly"].value_counts())
