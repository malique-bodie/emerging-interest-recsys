# Emerging-Interest-Aware Recommender

Personalization that combines a customer's **long-term profile** with **emerging interest signals** to rank the categories (a stand-in for offers/products) a customer is most likely to want next, with a human-readable reason for each recommendation.

> **Status:** in progress. Results tables below are templates until filled in with real numbers.

## Why this project

Long-term preference models are good at "what this customer usually buys" and bad at "what this customer just started caring about." Recent behavior is a noisy but valuable signal, and the hard part is telling a *real, user-specific emerging interest* apart from *population-wide seasonality*. This project:

1. Defines "emerging interest" operationally and measurably.
2. Fuses it with a long-term profile in several ways (feature-level and learned).
3. Evaluates specifically on the users and moments where emerging interest matters, not just on aggregate metrics.
4. Produces explainable recommendations (reason codes), as personalization for financial products requires.

## Dataset

[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) (Kaggle): timestamped purchase transactions, customer table, and article metadata, from 2018-09 to 2020-09.

- **Items = `product_type_name`** (~130 categories). Categories act as a proxy for merchant categories / offer types, and the small item space lets us score *every* category per user without a heavy candidate-generation stage.
- **Data is not redistributed.** Download it yourself under Kaggle's terms (review the competition rules for permitted use) and place it in `data/raw/`. `data/` is git-ignored.
- **Fashion retail is a proxy, not card-offer data.** See [Limitations](#limitations).

## Problem definition

For each customer `u` and a **cutoff date `T`**, using only events strictly before `T`, rank all categories by likelihood of purchase in the **next 14 days** `[T, T+14)`.

| Split | Feature window | Target window |
|---|---|---|
| Train | multiple cutoffs, every 14 days, earlier than validation | the 14 days after each cutoff |
| Validation | events before `T_val` (default 2020-08-26) | 2020-08-26 to 2020-09-08 |
| Test | events before `T_test` (default 2020-09-09) | 2020-09-09 to 2020-09-22 |

Cutoffs are parameters in `configs/default.yaml`. Evaluate on a **random sample of ~50-100k customers** with enough history to be meaningful (configurable minimum transactions).

### Leakage rules (enforced by tests)
- All user and global features computed from events `< T` only.
- Global trend/popularity features also computed from `< T` only. Never use target-window popularity.
- No customer demographic features (see [Design decisions](#design-decisions)).

## Defining "emerging interest"

Let `share_long(u,c)` be the customer's share of purchases in category `c` over their full (time-decayed) history, and `share_recent(u,c)` the share over the last 14/30 days. Both are smoothed (Laplace / Dirichlet prior) to avoid divide-by-zero on sparse users.

| Signal | Definition | Intuition |
|---|---|---|
| **Delta emergence** | `share_recent - share_long` | Absolute rise vs. the customer's own baseline |
| **Log-ratio emergence** | `log(share_recent / share_long)` | Relative surge; sensitive to small baselines |
| **Trend-adjusted emergence** | `share_recent(u,c) / global_recent_share(c)` relative to the customer's long-term ratio | Separates *personal* interest from *seasonal* trend |
| **Novelty flag** | category never purchased before `T` | Strict "new interest" |
| **Lapsed-return flag** | category not purchased in 90+ days, now active | Re-emerging interest |
| **User drift** | `KL(recent distribution || long-term distribution)` | How much this customer's behavior is shifting overall |

Trend-adjusted emergence is the key differentiator: a category surging for *everyone* in a season is not an emerging interest for *this* customer.

## Models

| ID | Model | Purpose |
|---|---|---|
| M0 | Global recent popularity | Floor baseline |
| M1 | Long-term only (decayed frequency, optionally ALS / two-tower) | Strong "profile" baseline |
| M2 | Short-term only (recent frequency, then GRU4Rec/SASRec-style sequence model on last ~50 events) | Recency baseline |
| M3 | **LightGBM LambdaRank** with long-term + short-term + emerging features | Feature-level fusion; practical and strong |
| M4 | **Gated neural fusion** (PyTorch): `user_repr = g * long_emb + (1-g) * short_emb`, gate `g` conditioned on drift/recency | Learned fusion; interpretable gate |

M3 is required. M4 is the stretch goal if Days 1-2 stay on schedule.

**Candidate set:** score the top ~40 categories per user (union of long-term top, recent top, and globally trending), and report the **candidate recall ceiling** so ranking metrics are interpretable. If compute allows, score all ~130 and skip candidate generation.

## Evaluation

**Metrics:** Recall@5/10, NDCG@5/10, MAP@10, catalog coverage, novelty (share of recommendations not in the user's history).

**Slices (the point of the project):**
1. **All users**: overall quality.
2. **Emerging-new**: users with ≥1 target category never purchased before `T`; measure recall of *those* categories.
3. **Emerging-lapsed**: same, for lapsed-return categories.
4. **High drift**: top decile of user KL drift.
5. **Sparse history**: users with few transactions (cold-ish start).

**Ablations:** remove each signal family (long-term, short-term, emerging, trend adjustment) and report the delta. Compare M0-M4 on every slice.

### Results (fill in)

| Model | Recall@10 (all) | NDCG@10 (all) | Recall@10 (emerging-new) | Recall@10 (high drift) | Coverage |
|---|---|---|---|---|---|
| M0 Popularity | | | | | |
| M1 Long-term | | | | | |
| M2 Short-term | | | | | |
| M3 LGBM fusion | | | | | |
| M4 Gated fusion | | | | | |

Add a chart: Recall@10 by slice per model, and a feature-importance / gate-value plot.

## Explainability (reason codes)

Each recommendation returns the top driver, e.g.:

- `long_term_affinity`: "You regularly buy this category."
- `emerging_interest`: "Recent surge in this category vs. your usual pattern (+Δ)."
- `trending_for_you`: "Rising for customers like you."

For M3, derive reasons from SHAP values (`shap.TreeExplainer`); for M4, from the gate value and the nearest long/short contribution. Reasons are generated from templates, so they are deterministic and auditable.

## Design decisions

- **No demographic features.** `age`, `postal_code`, and similar fields in `customers.csv` are deliberately excluded. This mirrors common practice for personalization in regulated financial marketing and keeps the model behavior-driven.
- **Temporal splits only.** No random splits. They leak future behavior.
- **Category-level targets.** Keeps the problem tractable in a week and focuses on *interest*, not SKU-level noise.
- **Separate personal emergence from seasonality.** Evaluated explicitly through trend-adjusted features and the ablation.

## Repo layout

```
.
├── README.md
├── configs/default.yaml          # cutoffs, sample size, windows, hyperparams
├── data/                         # git-ignored (raw/, processed/)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_emerging_signal_analysis.ipynb
├── src/
│   ├── data/                     # loading, sampling, temporal splits
│   ├── features/                 # long-term, short-term, emergence, drift
│   ├── models/                   # popularity, long_term, sequence, lgbm, gated_fusion
│   ├── eval/                     # metrics, slices, ablations
│   ├── explain/                  # reason codes (SHAP / gate)
│   └── serve/app.py              # FastAPI
├── tests/                        # leakage + metric unit tests
├── reports/                      # figures, results tables, write-up
├── Dockerfile
├── pyproject.toml / requirements.txt
└── Makefile                      # make data | features | train | eval | serve
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pandas/polars, pyarrow, lightgbm, torch, scikit-learn, shap, fastapi, uvicorn, matplotlib, pytest
# Download the Kaggle dataset into data/raw/ (requires accepting the competition rules)
make data features train eval
make serve   # http://localhost:8000/docs
```

Pin versions in `requirements.txt` once things work, and set random seeds in the config for reproducibility.

## Serving

`GET /recommend?customer_id=<id>&k=5` returns:

```json
{
  "customer_id": "…",
  "recommendations": [
    {"category": "…", "score": 0.0, "reason": "emerging_interest", "explanation": "…"}
  ]
}
```

Features are precomputed to parquet and loaded at startup (no live feature store needed for a demo). Include a `Dockerfile` and a `curl` example in this README.

## 5-day build plan

### Day 1: Framing, data, baselines
- [ ] Download data, load with pyarrow/polars, subsample customers
- [ ] EDA: category distribution, purchase frequency, seasonality over time
- [ ] Implement temporal splitter and **leakage tests**
- [ ] Implement metrics (Recall/NDCG/MAP) with unit tests on toy cases
- [ ] M0 popularity and M1 long-term baselines; record numbers
- **Exit criteria:** reproducible baseline table on val and test cutoffs

### Day 2: Emerging signals and tabular fusion
- [ ] Build long-term, short-term, emergence, drift features (all `< T`)
- [ ] Notebook: sanity-check emergence signals (do high-emergence categories actually get bought more?)
- [ ] Build candidate set and report candidate recall ceiling
- [ ] Train M3 LightGBM LambdaRank; tune lightly on val
- **Exit criteria:** M3 beats M1 on at least one slice, or you understand why not

### Day 3: Sequence model and learned fusion
- [ ] M2 short-term sequence model (GRU4Rec/SASRec-style on last ~50 events)
- [ ] M4 gated fusion (stretch): long embedding + short embedding with a learned gate
- [ ] Inspect gate behavior vs. user drift (does it rely on short-term more when drift is high?)
- **Cut list if behind:** drop M4, keep M2 as a simple recency baseline

### Day 4: Evaluation, ablations, explainability
- [ ] Run all models on all slices; fill the results table
- [ ] Ablations: remove each signal family, including trend adjustment
- [ ] Error analysis: where does each model fail?
- [ ] Reason codes via SHAP/gate; spot-check 20 examples by hand
- **Exit criteria:** slice results and ablation table you can defend

### Day 5: Packaging and write-up
- [ ] FastAPI endpoint, Dockerfile, curl example
- [ ] Clean README: final results, charts, limitations, how to reproduce
- [ ] Write-up (blog or LinkedIn): problem, approach, what worked, what didn't
- [ ] Final pass: tests green, seeds fixed, no data committed
- **Exit criteria:** a stranger can clone, run, and reproduce the main table

## Limitations

- **Domain gap.** Fashion retail purchases are not card-offer engagement. Categories are only a proxy for merchants/offers.
- **Offline ≠ online.** Offline ranking metrics do not measure incremental lift. Real offer personalization needs A/B tests and uplift modeling.
- **Seasonality.** Two years of data limits how well seasonal vs. personal effects can be separated.
- **Category granularity.** Category-level targets hide SKU-level behavior.
- **Sampling.** Results are on a customer sample, not the full population.

## Future work

- Uplift / causal modeling instead of pure propensity
- Calibrated probabilities and offer-budget constraints
- LLM-generated explanations compared against template reasons
- Online evaluation design (holdouts, interleaving)

## License

MIT (code only). Dataset subject to Kaggle's competition terms.
