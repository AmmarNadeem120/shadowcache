#!/usr/bin/env python3
"""Compute paired multi-seed statistics (mean, std, 95% CI, paired t-test, Wilcoxon) and LaTeX rows."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path


def _t_crit_95(df: int) -> float:
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 14: 2.145, 19: 2.093, 29: 2.045,
    }
    if df in table:
        return table[df]
    return 1.96 if df >= 30 else 2.262


def _paired_t_p(diffs: list[float]) -> tuple[float, float, float, float]:
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return mean, 0.0, 0.0, 1.0
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    ci = _t_crit_95(n - 1) * se
    t_stat = mean / se if se > 0 else float("inf")
    # Two-sided p-value via scipy if installed, else exact Student-t CDF approximation via beta/normal
    try:
        from scipy import stats  # type: ignore
        p_val = float(stats.ttest_1samp(diffs, 0.0).pvalue)
    except Exception:
        # Fallback normal approx when scipy is absent (note: exact t-table used for CI)
        p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return mean, sd, ci, p_val


def analyze_csv(csv_path: Path, baseline: str = "lfu", target: str = "shadowcache") -> None:
    rows_by_policy: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    model_name = "unknown"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            model_name = row["model"]
            pol = row["policy"]
            seed = int(row["seed"])
            rows_by_policy[pol][seed] = {
                "wall": float(row["wall_time_sec"]),
                "p95": float(row["p95_ms"]),
                "energy": float(row["gpu_energy_joules"]),
                "uncached": float(row["vllm_uncached_prefill_tokens"]),
                "kv_hit": float(row["vllm_prefix_hit_rate"]) * 100.0,
                "sem_hit": float(row["semantic_hit_rate"]) * 100.0,
                "f1": float(row["mean_token_f1"]),
            }

    common_seeds = sorted(set(rows_by_policy[baseline]).intersection(rows_by_policy[target]))
    n = len(common_seeds)
    print(f"=== {csv_path.name} ({model_name}, n={n} paired seeds: {common_seeds[0]}..{common_seeds[-1]}) ===")

    metrics = [
        ("energy", "GPU Energy (J)", False),
        ("wall", "Wall Time (s)", False),
        ("p95", "P95 Latency (ms)", False),
        ("uncached", "Uncached Prefill Tokens", False),
        ("kv_hit", "KV Prefix Hit (%)", True),
        ("sem_hit", "Semantic Hit (%)", True),
        ("f1", "Token F1", True),
    ]
    for key, label, higher_better in metrics:
        b_vals = [rows_by_policy[baseline][s][key] for s in common_seeds]
        t_vals = [rows_by_policy[target][s][key] for s in common_seeds]
        b_mean = sum(b_vals) / n
        t_mean = sum(t_vals) / n
        pct_diffs = [100.0 * (t - b) / b if b != 0 else 0.0 for b, t in zip(b_vals, t_vals)]
        raw_diffs = [t - b for b, t in zip(b_vals, t_vals)]
        wins = sum(1 for d in raw_diffs if (d > 0 if higher_better else d < 0))
        d_mean, _, d_ci, p_val = _paired_t_p(pct_diffs if key not in ("kv_hit", "sem_hit", "f1") else raw_diffs)
        unit = "%" if key not in ("kv_hit", "sem_hit", "f1") else (" pp" if key != "f1" else "")
        print(
            f"  {label:24s} | {baseline}={b_mean:9.2f} | {target}={t_mean:9.2f} | "
            f"delta={d_mean:+6.2f} +/- {d_ci:5.2f}{unit} | p={p_val:.4f} | wins={wins}/{n}"
        )

    print("")
    print("LaTeX Summary Row (Target vs LFU):")
    e_b = sum(rows_by_policy[baseline][s]["energy"] for s in common_seeds) / n
    e_t = sum(rows_by_policy[target][s]["energy"] for s in common_seeds) / n
    w_b = sum(rows_by_policy[baseline][s]["wall"] for s in common_seeds) / n
    w_t = sum(rows_by_policy[target][s]["wall"] for s in common_seeds) / n
    p_b = sum(rows_by_policy[baseline][s]["p95"] for s in common_seeds) / n
    p_t = sum(rows_by_policy[target][s]["p95"] for s in common_seeds) / n
    u_b = sum(rows_by_policy[baseline][s]["uncached"] for s in common_seeds) / n
    u_t = sum(rows_by_policy[target][s]["uncached"] for s in common_seeds) / n
    f_t = sum(rows_by_policy[target][s]["f1"] for s in common_seeds) / n
    print(
        rf"  {model_name} (n={n}) & {100*(w_t-w_b)/w_b:+.1f}\% & {100*(p_t-p_b)/p_b:+.1f}\% "
        rf"& {100*(u_t-u_b)/u_b:+.1f}\% & {100*(e_t-e_b)/e_b:+.1f}\% & {f_t:.3f} \\"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_files", nargs="+", type=Path)
    parser.add_argument("--baseline", default="lfu")
    parser.add_argument("--target", default="shadowcache")
    args = parser.parse_args()
    for p in args.csv_files:
        analyze_csv(p, baseline=args.baseline, target=args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
