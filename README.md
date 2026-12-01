# CineMatch: Multi-Stage Hybrid Recommendation Engine

An end-to-end, full-stack movie recommendation platform combining vectorized **SVD** collaborative filtering with **384-dimensional FAISS** semantic vector search, real-time session re-ranking, and **Maximal Marginal Relevance (MMR)** diversity optimization.

Built with a **FastAPI** backend, **Next.js 16 (App Router) / React 19** cinema client, and orchestrated via **Docker Compose**.

---

## 🏛️ System Architecture

CineMatch scores the full **1,782-title catalog** (**1,682** MovieLens 100K films + **100** TMDB contemporary releases) in sub-2ms latency using vectorized matrix operations and L2-normalized inner-product search:

```text
[ User Interaction / Search Query ]
                    |
                    v
+----------------------------------------------------------+
| Stage 1: Full-Catalog Vectorized Retrieval & Scoring     |
| - Vectorized SVD Matrix Factorization (50 factors):      |
|   Single NumPy dot product over all 1,782 items (1.76ms) |
| - FAISS Vector Search (IndexFlatIP, 384-dim):            |
|   L2-normalized cosine similarity search (4.07ms)        |
+----------------------------┬-------------------------------+
                             | (Full unseen catalog)
                             v
+----------------------------------------------------------+
| Stage 2: Hybrid Scoring & Live Session Adaptation        |
| - Validation-tuned blend of SVD predictions, community   |
|   baselines, and real-time session centroid projection   |
| - Sub-2ms end-to-end full-catalog scoring (1.72ms p50)   |
+----------------------------┬-------------------------------+
                             | (Top-40 candidate pool)
                             v
+----------------------------------------------------------+
| Stage 3: MMR Diversification Layer (L3)                  |
| - Maximal Marginal Relevance with tunable lambda         |
| - Boosts Intra-List Diversity (+13.2% at lambda=0.65)    |
+----------------------------┬-------------------------------+
                             | (Top-10 recommendations)
                             v
+----------------------------------------------------------+
| Async Metadata Enrichment (Async httpx + TMDB)           |
| - Poster artwork resolution & plot synopsis ingestion    |
| - Rate-limited concurrency pool (asyncio.Semaphore(5))   |
| - Disk-hydrated in-memory metadata cache                 |
+----------------------------------------------------------+
```

---

## 🔬 Offline Evaluation & Benchmarks

The evaluation harness (`backend/evaluate.py`) enforces a strict, leak-free protocol (`seed=42`):
- **Disjoint Splits:** 30 validation users for hyperparameter selection and 50 held-out test users (`80%` train / `20%` held-out test split per user).
- **Zero Leakage:** SVD (`n_factors=50`, `n_epochs=20`) is retrained strictly on training ratings, FAISS user centroids are built exclusively from training likes, and all training items are excluded from candidate ranking.
- **Full-Catalog Ranking:** Every method scores all unseen items across the full **1,782-title catalog** with binary relevance ($\text{rating} \ge 4.0$ in hold-out).

### 1. Ranking Quality, Diversity & Coverage (50 Test Users, Full Catalog)

| Method | NDCG@10 (mean ± SD) | Precision@10 | Recall@10 | ILD@10 | Catalog Coverage |
|---|:---:|:---:|:---:|:---:|:---:|
| **Popularity (min 20 ratings)** | $0.0715 \pm 0.1292$ | 0.0780 | 0.0470 | 0.5942 | 1.3% (24 / 1,782) |
| **Content-only FAISS** | $0.0197 \pm 0.0678$ | 0.0120 | 0.0274 | 0.3009 | 6.3% (113 / 1,782) |
| **SVD-only (50 factors)** | **$0.0776 \pm 0.1393$** | **0.0700** | **0.0379** | 0.6217 | 4.4% (79 / 1,782) |
| **Hybrid (`bw=0.00`, `mb=0.00`)** | $0.0751 \pm 0.1401$ | 0.0640 | 0.0360 | 0.6205 | 4.9% (87 / 1,782) |
| **Hybrid + MMR ($\lambda = 0.65$)** | $0.0655 \pm 0.1316$ | 0.0580 | 0.0248 | **0.7026** | **5.9% (106 / 1,782)** |

- **Paired Bootstrap 95% CIs (`10,000` resamples, `NDCG@10`):**
  - `Hybrid - SVD-only`: $-0.0026$ ($95\% \text{ CI}: [-0.0135, +0.0075]$)
  - `Hybrid - Popularity`: $+0.0035$ ($95\% \text{ CI}: [-0.0276, +0.0361]$)
- **Maximal Marginal Relevance (MMR):**
  $$\text{MMR}(d) = \arg\max_{d \in R \setminus S} \left[ \lambda \cdot \text{Sim}_1(d, q) - (1 - \lambda) \max_{s \in S} \text{Sim}_2(d, s) \right]$$
  Applying MMR ($\lambda = 0.65$) increases **Intra-List Diversity (ILD@10)** from `0.6205` to `0.7026` (**+13.2% lift**) and raises catalog coverage from `4.9%` to `5.9%`. Users can tune $\lambda \in [0.2, 1.0]$ interactively in the UI.

### 2. Full-Catalog Inference Latency (200 Runs, 1,782 Items)

Vectorizing SVD dot products and catalog scoring reduced full-catalog Hybrid latency from `216.41 ms` to **`1.72 ms` p50** (>125× speedup):

| Method | p50 | p95 | p99 |
|---|:---:|:---:|:---:|
| **FAISS-only (Content)** | 4.07 ms | 5.48 ms | 6.39 ms |
| **SVD-only (Vectorized)** | 1.76 ms | 2.79 ms | 3.21 ms |
| **Hybrid (Vectorized)** | **1.72 ms** | **2.45 ms** | **2.62 ms** |
| **Hybrid + MMR ($\lambda = 0.65$)** | **2.08 ms** | **2.95 ms** | **3.49 ms** |

---

## ⚡ Tech Stack

- **Backend & ML Inference:** Python `3.10`, FastAPI, FAISS (`IndexFlatIP`), `scikit-surprise` (SVD), NumPy, Pandas, PyArrow.
- **Asynchronous Enrichment:** `httpx`, `asyncio`, TMDB REST API.
- **Frontend:** Next.js `16.3.4` (App Router), React `19.2.8`, TypeScript, Tailwind CSS, `lucide-react`.
- **DevOps & Containers:** Docker, Docker Compose, multi-stage `node:20-alpine` standalone build (`288 MB` frontend image).

---

## 🚀 Quickstart with Docker Compose

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
- A [TMDB API Key](https://www.themoviedb.org/documentation/api).

### 1. Clone the Repository

```bash
git clone https://github.com/harshvardhanshukla201-svg/cinematch-recsys.git
cd cinematch-recsys
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
TMDB_API_KEY=your_tmdb_api_key_here
```

### 3. Spin Up the Platform

```bash
docker compose up --build -d
```

### 4. Access the Services

- **Cinema Web UI:** `http://localhost:3000`
- **FastAPI Interactive Docs:** `http://localhost:8000/docs`
- **Backend Health Check:** `http://localhost:8000/`

---

## 💻 Local Development Setup (Without Docker)

### Backend Setup

```bash
cd backend
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # macOS/Linux

pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

---

## 📊 Reproducing Offline Benchmarks

Run the validation grid search, leak-free hold-out evaluation, paired bootstrap confidence intervals, and full-catalog latency benchmark:

```bash
cd backend
python evaluate.py
```