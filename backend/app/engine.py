import pickle
from pathlib import Path
from typing import Any, List, Dict, Optional, Set
import pandas as pd
import numpy as np
import faiss

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"
MODERN_CATALOG_PATH = DATA_DIR / "modern_movies.parquet"


def clean_overview(val: Any) -> str:
    """Sanitizes Pandas NaN or stringified null variations into clean empty strings."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "null", "undefined") else s


class HybridRecommendationEngine:
    def __init__(self):
        self.movies_df = None
        self.ratings_df = None
        self.svd_model = None
        self.lgbm_ranker = None
        self.faiss_index = None
        self.content_embeddings = None
        self.movie_id_to_idx = {}
        self.idx_to_movie_id = {}
        self.mean_ratings = {}
        self.catalog_movie_ids = None
        self.catalog_benchmarks = None
        self.catalog_is_modern = None
        self.seen_by_user: Dict[int, Set[int]] = {}
        self.user_session_interactions: Dict[int, List[int]] = {}
        self.load_artifacts()

    def load_artifacts(self):
        print("⚡ Loading MovieLens core artifacts from artifacts directory...")
        self.movies_df = pd.read_parquet(ARTIFACTS_DIR / "movies.parquet")
        self.ratings_df = pd.read_parquet(ARTIFACTS_DIR / "ratings.parquet")

        mean_series = self.ratings_df.groupby("movie_id")["rating"].mean()
        self.mean_ratings = mean_series.to_dict()

        with open(ARTIFACTS_DIR / "svd_model.pkl", "rb") as f:
            self.svd_model = pickle.load(f)

        with open(ARTIFACTS_DIR / "hybrid_lgb.pkl", "rb") as f:
            self.lgbm_ranker = pickle.load(f)

        base_embeddings = np.load(ARTIFACTS_DIR / "movie_embeddings.npy").astype("float32")

        if "genre_str" not in self.movies_df.columns:
            self.movies_df["genre_str"] = (
                self.movies_df["genres"].astype(str) if "genres" in self.movies_df.columns else "Film"
            )

        self.movies_df["is_modern"] = 0

        if MODERN_CATALOG_PATH.exists():
            print("🚀 Merging modern cinema catalog into FAISS vector space...")
            modern_df = pd.read_parquet(MODERN_CATALOG_PATH)
            if "genres" not in modern_df.columns:
                modern_df["genres"] = "Action, Adventure, Sci-Fi"
            if "genre_str" not in modern_df.columns:
                modern_df["genre_str"] = modern_df["genres"].astype(str)

            modern_df["is_modern"] = 1
            modern_embeddings = np.vstack(modern_df["embedding"].values).astype("float32")

            self.content_embeddings = np.vstack([base_embeddings, modern_embeddings])
            self.movies_df = pd.concat([self.movies_df, modern_df], ignore_index=True)
        else:
            self.content_embeddings = base_embeddings

        faiss.normalize_L2(self.content_embeddings)

        dim = self.content_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.content_embeddings)

        self.movie_id_to_idx = {int(row["movie_id"]): i for i, row in self.movies_df.iterrows()}
        self.idx_to_movie_id = {i: int(row["movie_id"]) for i, row in self.movies_df.iterrows()}
        self._refresh_catalog_cache()
        print(f"✅ Catalog ready with {len(self.movies_df)} titles in {dim}-dim semantic space.")

    def _refresh_catalog_cache(self):
        """Precomputes vectorized catalog arrays and user seen-item sets for O(1) lookup."""
        self.catalog_movie_ids = self.movies_df["movie_id"].astype(int).to_numpy()
        self.catalog_is_modern = self.movies_df["is_modern"].astype(np.float32).to_numpy()
        self.catalog_benchmarks = np.array(
            [self.get_film_benchmark_rating(row) for _, row in self.movies_df.iterrows()],
            dtype=np.float32,
        )
        self.seen_by_user = {
            int(uid): set(grp["movie_id"].astype(int).tolist())
            for uid, grp in self.ratings_df.groupby("user_id")
        }

    def get_film_benchmark_rating(self, row: pd.Series) -> float:
        if "vote_average" in row and pd.notna(row["vote_average"]):
            val = float(row["vote_average"])
            if val > 0:
                return round(val / 2.0, 1)

        m_id = int(row["movie_id"])
        if m_id in self.mean_ratings:
            return round(float(self.mean_ratings[m_id]), 1)

        return 3.6

    def predict_svd_rating(self, user_id: int, movie_id: int) -> float:
        try:
            _ = self.svd_model.trainset.to_inner_iid(movie_id)
            pred = float(self.svd_model.predict(uid=user_id, iid=movie_id).est)
            return round(min(5.0, max(1.0, pred)), 2)
        except Exception:
            row = self.movies_df[self.movies_df["movie_id"] == movie_id]
            if not row.empty:
                return round(self.get_film_benchmark_rating(row.iloc[0]), 2)
            return 3.5

    def predict_svd_vectorized(self, user_id: int) -> np.ndarray:
        """Computes SVD rating predictions across all catalog items via a single NumPy dot product."""
        ts = self.svd_model.trainset
        preds = self.catalog_benchmarks.copy()
        known_mask = np.array([int(m) in ts._raw2inner_id_items for m in self.catalog_movie_ids], dtype=bool)
        inner_iids = np.array([ts._raw2inner_id_items[int(m)] for m in self.catalog_movie_ids[known_mask]], dtype=int)

        if int(user_id) in ts._raw2inner_id_users:
            inner_uid = ts._raw2inner_id_users[int(user_id)]
            est = (
                ts.global_mean
                + self.svd_model.bu[inner_uid]
                + self.svd_model.bi[inner_iids]
                + np.dot(self.svd_model.qi[inner_iids], self.svd_model.pu[inner_uid])
            )
        else:
            est = ts.global_mean + self.svd_model.bi[inner_iids]

        preds[known_mask] = np.clip(est, 1.0, 5.0)
        return preds

    def record_user_feedback(self, user_id: int, movie_id: int) -> int:
        user_id = int(user_id)
        movie_id = int(movie_id)
        if user_id not in self.user_session_interactions:
            self.user_session_interactions[user_id] = []
        if movie_id not in self.user_session_interactions[user_id]:
            self.user_session_interactions[user_id].append(movie_id)
        return len(self.user_session_interactions[user_id])

    def clear_user_feedback(self, user_id: int):
        self.user_session_interactions.pop(int(user_id), None)

    def _get_seen_movie_ids(self, user_id: int) -> Set[int]:
        seen = set(self.seen_by_user.get(int(user_id), set()))
        seen.update(self.user_session_interactions.get(int(user_id), []))
        return seen

    def get_similar_movies(self, movie_id: int, top_k: int = 10, lambda_mult: float = 0.65) -> List[Dict]:
        movie_id = int(movie_id)
        if movie_id not in self.movie_id_to_idx:
            return []

        seed_idx = self.movie_id_to_idx[movie_id]
        query_vec = self.content_embeddings[seed_idx : seed_idx + 1]

        candidate_pool_size = min(top_k * 4, len(self.movies_df) - 1)
        _, candidate_indices = self.faiss_index.search(query_vec, candidate_pool_size + 1)

        filtered_indices = [idx for idx in candidate_indices[0] if idx != seed_idx][:candidate_pool_size]
        if not filtered_indices:
            return []

        candidate_embeddings = self.content_embeddings[filtered_indices]
        query_similarities = np.dot(candidate_embeddings, query_vec.T).squeeze()

        selected_indices = []
        selected_candidate_pos = []
        unselected_candidate_pos = list(range(len(filtered_indices)))

        for _ in range(min(top_k, len(filtered_indices))):
            if not selected_candidate_pos:
                best_pos = int(np.argmax(query_similarities))
            else:
                selected_embeds = candidate_embeddings[selected_candidate_pos]
                inter_sims = np.dot(candidate_embeddings[unselected_candidate_pos], selected_embeds.T)
                max_inter_sims = np.max(inter_sims, axis=1)

                mmr_scores = (
                    lambda_mult * query_similarities[unselected_candidate_pos]
                    - (1.0 - lambda_mult) * max_inter_sims
                )
                best_sub_idx = int(np.argmax(mmr_scores))
                best_pos = unselected_candidate_pos[best_sub_idx]

            selected_candidate_pos.append(best_pos)
            unselected_candidate_pos.remove(best_pos)
            selected_indices.append(filtered_indices[best_pos])

        results = []
        for orig_idx in selected_indices:
            m_id = self.idx_to_movie_id[orig_idx]
            row = self.movies_df.iloc[orig_idx]

            true_rating = self.get_film_benchmark_rating(row)
            cosine_score = float(np.dot(self.content_embeddings[orig_idx], query_vec.squeeze()))
            pct_match = int(round(cosine_score * 100))

            results.append({
                "movie_id": m_id,
                "title": str(row["title"]),
                "genres": str(row.get("genre_str", "Film")),
                "score": true_rating,
                "reason": f"Semantic Match ({pct_match}% affinity)",
                "poster_url": str(row.get("poster_url", "")),
                "overview": clean_overview(row.get("overview", "")),
            })

        return results

    def recommend_collaborative(self, user_id: int, k: int = 10, exclude_ids: Optional[Set[int]] = None) -> List[Dict]:
        seen = exclude_ids if exclude_ids is not None else self._get_seen_movie_ids(user_id)
        preds = self.predict_svd_vectorized(int(user_id))

        if seen:
            mask = np.isin(self.catalog_movie_ids, list(seen), invert=True)
            valid_idxs = np.nonzero(mask)[0]
        else:
            valid_idxs = np.arange(len(self.catalog_movie_ids))

        valid_preds = preds[valid_idxs]
        top_local = np.argpartition(-valid_preds, min(k, len(valid_preds) - 1))[:k]
        top_local = top_local[np.argsort(-valid_preds[top_local])]
        chosen_idxs = valid_idxs[top_local]

        recs = []
        for idx in chosen_idxs:
            row = self.movies_df.iloc[int(idx)]
            score = round(float(preds[int(idx)]), 2)
            recs.append({
                "movie_id": int(self.catalog_movie_ids[int(idx)]),
                "title": str(row["title"]),
                "genres": str(row.get("genre_str", "Film")),
                "score": round(score, 1),
                "reason": f"Collaborative Filtering ({score:.1f}★)",
                "poster_url": str(row.get("poster_url", "")),
                "overview": clean_overview(row.get("overview", "")),
            })
        return recs

    def recommend_hybrid(
        self,
        user_id: int,
        k: int = 10,
        exclude_ids: Optional[Set[int]] = None,
        lambda_mult: Optional[float] = None,
        benchmark_weight: float = 0.0,
        modern_boost: float = 0.0,
    ) -> List[Dict]:
        user_id = int(user_id)
        seen = exclude_ids if exclude_ids is not None else self._get_seen_movie_ids(user_id)
        session_likes = self.user_session_interactions.get(user_id, [])

        svd_preds = self.predict_svd_vectorized(user_id)
        blended = (
            (1.0 - benchmark_weight) * svd_preds
            + benchmark_weight * self.catalog_benchmarks
            + modern_boost * self.catalog_is_modern
        )

        session_bonus = np.zeros(len(self.catalog_movie_ids), dtype=np.float32)
        if session_likes:
            valid_s_idxs = [self.movie_id_to_idx[mid] for mid in session_likes if mid in self.movie_id_to_idx]
            if valid_s_idxs:
                session_vector = np.mean(self.content_embeddings[valid_s_idxs], axis=0)
                norm = np.linalg.norm(session_vector)
                if norm > 0:
                    session_vector /= norm
                sims = np.dot(self.content_embeddings, session_vector)
                session_bonus = np.maximum(0.0, sims) * 0.8

        final_scores = np.round(np.clip(blended + session_bonus, 1.0, 5.0), 1)

        if seen:
            mask = np.isin(self.catalog_movie_ids, list(seen), invert=True)
            valid_idxs = np.nonzero(mask)[0]
        else:
            valid_idxs = np.arange(len(self.catalog_movie_ids))

        pool_size = min(k * 4, len(valid_idxs)) if lambda_mult is not None else min(k, len(valid_idxs))
        valid_scores = final_scores[valid_idxs]
        top_local = np.argpartition(-valid_scores, max(0, pool_size - 1))[:pool_size]
        top_local = top_local[np.argsort(-valid_scores[top_local])]
        chosen_idxs = valid_idxs[top_local]

        if lambda_mult is not None and len(chosen_idxs) > 1:
            cand_scores = final_scores[chosen_idxs] / 5.0
            cand_embeds = self.content_embeddings[chosen_idxs]
            sel, unsel = [], list(range(len(chosen_idxs)))
            for _ in range(min(k, len(chosen_idxs))):
                if not sel:
                    bp = int(np.argmax(cand_scores))
                else:
                    inter = np.dot(cand_embeds[unsel], cand_embeds[sel].T)
                    mmr = lambda_mult * cand_scores[unsel] - (1.0 - lambda_mult) * np.max(inter, axis=1)
                    bp = unsel[int(np.argmax(mmr))]
                sel.append(bp)
                unsel.remove(bp)
            chosen_idxs = chosen_idxs[sel]

        recs = []
        for idx in chosen_idxs:
            idx_i = int(idx)
            row = self.movies_df.iloc[idx_i]
            if session_bonus[idx_i] > 0.25:
                reason = "Real-time: Elevated via your live session likes"
            elif self.catalog_is_modern[idx_i] > 0.5:
                reason = "Hybrid: High predicted affinity + contemporary release"
            else:
                reason = "Hybrid: Blends personalized taste with critical consensus"

            recs.append({
                "movie_id": int(self.catalog_movie_ids[idx_i]),
                "title": str(row["title"]),
                "genres": str(row.get("genre_str", "Film")),
                "score": float(final_scores[idx_i]),
                "reason": reason,
                "poster_url": str(row.get("poster_url", "")),
                "overview": clean_overview(row.get("overview", "")),
            })
        return recs

    def recommend_content(self, user_id: int, k: int = 10, exclude_ids: Optional[Set[int]] = None) -> List[Dict]:
        seen = exclude_ids if exclude_ids is not None else self._get_seen_movie_ids(user_id)
        user_ratings = self.ratings_df[(self.ratings_df["user_id"] == user_id) & (self.ratings_df["movie_id"].isin(seen))]
        liked = user_ratings[user_ratings["rating"] >= 4.0]["movie_id"].astype(int).tolist()
        seed_ids = liked if liked else user_ratings["movie_id"].astype(int).tolist()
        if not seed_ids:
            seed_ids = [1]

        valid_idxs = [self.movie_id_to_idx[m] for m in seed_ids if m in self.movie_id_to_idx]
        profile_vec = np.mean(self.content_embeddings[valid_idxs], axis=0, keepdims=True)
        faiss.normalize_L2(profile_vec)

        _, indices = self.faiss_index.search(profile_vec, len(self.movies_df))
        recs = []
        for idx in indices[0]:
            idx_i = int(idx)
            m_id = self.idx_to_movie_id[idx_i]
            if m_id in seen:
                continue
            row = self.movies_df.iloc[idx_i]
            sim = float(np.dot(self.content_embeddings[idx_i], profile_vec.squeeze()))
            recs.append({
                "movie_id": m_id,
                "title": str(row["title"]),
                "genres": str(row.get("genre_str", "Film")),
                "score": self.get_film_benchmark_rating(row),
                "reason": f"Profile Cosine Match ({int(round(sim * 100))}%)",
                "poster_url": str(row.get("poster_url", "")),
                "overview": clean_overview(row.get("overview", "")),
            })
            if len(recs) >= k:
                break
        return recs

    def recommend(self, user_id: int, mode: str = "hybrid", top_k: int = 10, lambda_mult: Optional[float] = None) -> List[Dict]:
        if mode == "content":
            return self.recommend_content(user_id, k=top_k)
        elif mode == "collaborative":
            return self.recommend_collaborative(user_id, k=top_k)
        return self.recommend_hybrid(user_id, k=top_k, lambda_mult=lambda_mult)


engine = HybridRecommendationEngine()