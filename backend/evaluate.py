"""
Strict Leak-Free Validation Tuning, Hold-Out Evaluation & Vectorized Latency Suite
- 50 sampled test users (seed=42) + 30 disjoint validation users
- 80% train / 20% hold-out split per validation & test user
- SVD retrained strictly on training split; FAISS profiles built from training split only
- Full 1,782-item catalog scored for every method, excluding training items
- Paired bootstrap 95% CIs (10,000 resamples) on NDCG@10 differences
"""

import sys
import time
from pathlib import Path
from typing import List, Dict, Set
import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from app.engine import engine


def compute_ndcg_at_k(rec_ids: List[int], relevant_set: Set[int], k: int = 10) -> float:
    gains = np.array([1.0 if mid in relevant_set else 0.0 for mid in rec_ids[:k]], dtype=float)
    discounts = np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum(gains / discounts))

    ideal_len = min(k, len(relevant_set))
    if ideal_len == 0:
        return 0.0
    ideal_gains = np.ones(ideal_len, dtype=float)
    idcg = float(np.sum(ideal_gains / np.log2(np.arange(2, ideal_len + 2))))
    return dcg / idcg if idcg > 0 else 0.0


def compute_intra_list_diversity(movie_ids: List[int]) -> float:
    """Mean pairwise cosine distance (1 - u·v) across all unique pairs in top-K."""
    indices = [engine.movie_id_to_idx[mid] for mid in movie_ids if mid in engine.movie_id_to_idx]
    if len(indices) < 2:
        return 0.0
    embeddings = engine.content_embeddings[indices]
    sim_matrix = np.dot(embeddings, embeddings.T)
    triu_indices = np.triu_indices(len(indices), k=1)
    return float(np.mean(1.0 - sim_matrix[triu_indices]))


def paired_bootstrap_ci(diff_array: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    n = len(diff_array)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff_array[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(np.mean(diff_array)), float(lo), float(hi)


def run_validation_and_test(k: int = 10, test_sample: int = 50, val_sample: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    all_users = np.sort(engine.ratings_df["user_id"].unique())

    # Sample 50 test users first (identical cohort to prior run), then 30 disjoint validation users
    test_users = rng.choice(all_users, size=test_sample, replace=False)
    remaining_users = np.setdiff1d(all_users, test_users)
    val_users = rng.choice(remaining_users, size=val_sample, replace=False)

    split_user_set = set(int(u) for u in test_users) | set(int(u) for u in val_users)

    train_parts = []
    holdout_relevant: Dict[int, Set[int]] = {}
    train_seen: Dict[int, Set[int]] = {}

    for uid, df in engine.ratings_df.groupby("user_id"):
        uid = int(uid)
        if uid in split_user_set:
            perm = rng.permutation(len(df))
            cut = max(1, int(round(0.20 * len(df))))
            test_slice = df.iloc[perm[:cut]]
            train_slice = df.iloc[perm[cut:]]
            holdout_relevant[uid] = set(test_slice[test_slice["rating"] >= 4.0]["movie_id"].astype(int))
            train_seen[uid] = set(train_slice["movie_id"].astype(int))
            train_parts.append(train_slice)
        else:
            train_parts.append(df)

    train_df = pd.concat(train_parts, ignore_index=True)

    # Retrain SVD strictly on 80% training ratings
    svd_strict = SVD(n_factors=50, n_epochs=20, random_state=seed)
    trainset = Dataset.load_from_df(
        train_df[["user_id", "movie_id", "rating"]], Reader(rating_scale=(1, 5))
    ).build_full_trainset()
    svd_strict.fit(trainset)

    orig_ratings = engine.ratings_df
    orig_svd = engine.svd_model
    orig_means = engine.mean_ratings

    engine.ratings_df = train_df
    engine.svd_model = svd_strict
    engine.mean_ratings = train_df.groupby("movie_id")["rating"].mean().to_dict()
    engine._refresh_catalog_cache()

    # ---------------------------------------------------------
    # STEP A: Validation Grid Search (30 disjoint val users only)
    # ---------------------------------------------------------
    bench_weights = [0.0, 0.1, 0.2, 0.35]
    modern_boosts = [0.0, 0.05, 0.1]

    val_eval_users = [int(u) for u in val_users if len(holdout_relevant[int(u)]) > 0]
    val_skipped = val_sample - len(val_eval_users)

    print(f"\n=== VALIDATION GRID SEARCH ({len(val_eval_users)}/{val_sample} valid users, {val_skipped} skipped, seed={seed}) ===")
    grid_rows = []
    best_ndcg = -1.0
    best_bw, best_mb = 0.0, 0.0

    for bw in bench_weights:
        for mb in modern_boosts:
            ndcgs = []
            for uid in val_eval_users:
                seen = train_seen[uid]
                rel_set = holdout_relevant[uid]
                recs = [
                    r["movie_id"]
                    for r in engine.recommend_hybrid(
                        uid, k=k, exclude_ids=seen, lambda_mult=None, benchmark_weight=bw, modern_boost=mb
                    )
                ]
                ndcgs.append(compute_ndcg_at_k(recs, rel_set, k))
            mean_val_ndcg = float(np.mean(ndcgs))
            grid_rows.append({
                "benchmark_weight": f"{bw:.2f}",
                "modern_boost": f"{mb:.2f}",
                "Val NDCG@10": f"{mean_val_ndcg:.4f}",
            })
            if mean_val_ndcg > best_ndcg:
                best_ndcg = mean_val_ndcg
                best_bw, best_mb = bw, mb

    print(pd.DataFrame(grid_rows).to_string(index=False))
    print(f"\nSelected from validation: benchmark_weight={best_bw:.2f}, modern_boost={best_mb:.2f} (Val NDCG@10={best_ndcg:.4f})")

    # ---------------------------------------------------------
    # STEP B: Final Hold-Out Evaluation on the 47 Test Users
    # ---------------------------------------------------------
    pop_stats = train_df.groupby("movie_id")["rating"].agg(["count", "mean"])
    pop_ranked = (
        pop_stats[pop_stats["count"] >= 20]
        .sort_values(["mean", "count"], ascending=False)
        .index.astype(int)
        .tolist()
    )

    methods = [
        "Popularity (min 20)",
        "Content-only FAISS",
        "SVD-only",
        f"Hybrid (bw={best_bw:.2f}, mb={best_mb:.2f})",
        "Hybrid+MMR (lambda=0.65)",
    ]
    results = {m: {"ndcg": [], "prec": [], "rec": [], "ild": [], "covered": set()} for m in methods}

    evaluated_test = 0
    skipped_test = 0

    for uid in test_users:
        uid = int(uid)
        rel_set = holdout_relevant[uid]
        if not rel_set:
            skipped_test += 1
            continue
        evaluated_test += 1
        seen = train_seen[uid]

        pop_recs = [m for m in pop_ranked if m not in seen][:k]
        content_recs = [r["movie_id"] for r in engine.recommend_content(uid, k=k, exclude_ids=seen)]
        svd_recs = [r["movie_id"] for r in engine.recommend_collaborative(uid, k=k, exclude_ids=seen)]
        hyb_recs = [
            r["movie_id"]
            for r in engine.recommend_hybrid(
                uid, k=k, exclude_ids=seen, lambda_mult=None, benchmark_weight=best_bw, modern_boost=best_mb
            )
        ]
        hyb_mmr_recs = [
            r["movie_id"]
            for r in engine.recommend_hybrid(
                uid, k=k, exclude_ids=seen, lambda_mult=0.65, benchmark_weight=best_bw, modern_boost=best_mb
            )
        ]

        rec_map = {
            "Popularity (min 20)": pop_recs,
            "Content-only FAISS": content_recs,
            "SVD-only": svd_recs,
            f"Hybrid (bw={best_bw:.2f}, mb={best_mb:.2f})": hyb_recs,
            "Hybrid+MMR (lambda=0.65)": hyb_mmr_recs,
        }

        for m_name, recs in rec_map.items():
            hits = len(set(recs) & rel_set)
            results[m_name]["ndcg"].append(compute_ndcg_at_k(recs, rel_set, k))
            results[m_name]["prec"].append(hits / float(k))
            results[m_name]["rec"].append(hits / float(len(rel_set)))
            results[m_name]["ild"].append(compute_intra_list_diversity(recs))
            results[m_name]["covered"].update(recs)

    # Restore original artifacts
    engine.ratings_df = orig_ratings
    engine.svd_model = orig_svd
    engine.mean_ratings = orig_means
    engine._refresh_catalog_cache()

    total_catalog = len(engine.movies_df)
    print(f"\n=== TABLE 1: STRICT TEST SET QUALITY ({evaluated_test}/{test_sample} evaluated, {skipped_test} skipped, seed={seed}) ===")
    t1_rows = []
    for m_name in methods:
        d = results[m_name]
        cov_n = len(d["covered"])
        t1_rows.append({
            "Method": m_name,
            "NDCG@10 (mean ± SD)": f"{np.mean(d['ndcg']):.4f} ± {np.std(d['ndcg']):.4f}",
            "Precision@10": f"{np.mean(d['prec']):.4f}",
            "Recall@10": f"{np.mean(d['rec']):.4f}",
            "ILD@10": f"{np.mean(d['ild']):.4f}",
            "Catalog coverage": f"{(cov_n / total_catalog) * 100:.1f}% ({cov_n}/{total_catalog})",
        })
    print(pd.DataFrame(t1_rows).to_string(index=False))

    hyb_key = f"Hybrid (bw={best_bw:.2f}, mb={best_mb:.2f})"
    hyb_arr = np.array(results[hyb_key]["ndcg"])
    svd_arr = np.array(results["SVD-only"]["ndcg"])
    pop_arr = np.array(results["Popularity (min 20)"]["ndcg"])

    diff_svd, lo_svd, hi_svd = paired_bootstrap_ci(hyb_arr - svd_arr, n_boot=10000, seed=seed)
    diff_pop, lo_pop, hi_pop = paired_bootstrap_ci(hyb_arr - pop_arr, n_boot=10000, seed=seed)

    print("\n=== PAIRED BOOTSTRAP 95% CONFIDENCE INTERVALS (10,000 RESAMPLES, NDCG@10) ===")
    print(f"Hybrid minus SVD-only   : {diff_svd:+.4f}  [95% CI: {lo_svd:+.4f}, {hi_svd:+.4f}]")
    print(f"Hybrid minus Popularity : {diff_pop:+.4f}  [95% CI: {lo_pop:+.4f}, {hi_pop:+.4f}]")

    return best_bw, best_mb


def run_latency_benchmark(bw: float, mb: float, runs: int = 200):
    print("\n=== TABLE 3: VECTORIZED FULL-CATALOG INFERENCE LATENCY (200 RUNS) ===")
    benchmarks = [
        ("FAISS-only (Content)", lambda u: engine.recommend_content(u, k=10)),
        ("SVD-only", lambda u: engine.recommend_collaborative(u, k=10)),
        ("Hybrid", lambda u: engine.recommend_hybrid(u, k=10, lambda_mult=None, benchmark_weight=bw, modern_boost=mb)),
        ("Hybrid+MMR (lambda=0.65)", lambda u: engine.recommend_hybrid(u, k=10, lambda_mult=0.65, benchmark_weight=bw, modern_boost=mb)),
    ]
    t3_rows = []
    for name, fn in benchmarks:
        times_ms = []
        for i in range(runs):
            uid = (i % 943) + 1
            t0 = time.perf_counter()
            fn(uid)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        t3_rows.append({
            "Method": name,
            "p50": f"{np.percentile(arr, 50):.2f} ms",
            "p95": f"{np.percentile(arr, 95):.2f} ms",
            "p99": f"{np.percentile(arr, 99):.2f} ms",
        })
    print(pd.DataFrame(t3_rows).to_string(index=False))


if __name__ == "__main__":
    bw, mb = run_validation_and_test(k=10, test_sample=50, val_sample=30, seed=42)
    run_latency_benchmark(bw=bw, mb=mb, runs=200)