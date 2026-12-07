# Steam Video Game Price Prediction

Predicting current store prices (USD) of **98,877 paid Steam games** (79,102 train / 19,775 test) from store metadata in R using `tidymodels` and `xgboost`. Compares **9 supervised regression models** across **338 engineered features** on a shared 5-fold cross-validation split with out-of-fold target encoding for 60,000+ developers and publishers.

> **Headline Result:** **4.66 USD** 5-fold CV RMSE (SE `0.064`) — a **28.8% reduction** vs. the mean-price baseline (`6.54 USD`) and **0.49 USD** ahead of penalised cubic-spline regression (`5.15 USD`).

---

## Key Findings

1. **Publisher & developer pricing tiers are the dominant signal.** Across studios with 6+ titles, split-half geometric mean prices correlate at ***r* = 0.92** (developers) and ***r* = 0.91** (publishers). Out-of-fold shrunk target encodings of publisher and developer price levels account for **~25% of total XGBoost split gain**, while every individual metadata feature contributes 1–3%.
2. **Non-linear interactions drive the gap between linear models and boosting.** Adding ridge or lasso penalties (`5.21` / `5.16 USD`) does not improve over unpenalised natural splines (`5.15 USD`) because with 79,102 games the linear models are bias-limited rather than variance-limited. Tree ensembles follow the textbook bias–variance progression: Single Tree (`5.30`) → Bagging (`4.90`) → Random Forest (`4.81`) → 5-seed XGBoost (`4.66 USD`).
3. **Tail skew bounds RMSE on premium titles.** Prices are strongly right-skewed (median `$3.59` vs. mean `$5.47`; 72% end in `.99` or `.49`). Because RMSE squares errors in USD, rare premium games (`>$20`) and studios unseen in training (~50% of test games) dominate residual squared error. Direct USD-scale training outperformed log-price with Duan smearing (`4.77` vs. `5.00 USD` in initial tuning).

---

## Visual Highlights

### Studio Price Consistency (Split-Half Reliability)
![Split-Half Price Consistency](assets/fig_split_half_consistency.png)

### Top-20 XGBoost Feature Importance (Gain) & Out-of-Fold Predictions
| Top-20 Features by Split Gain | Out-of-Fold Predictions vs. Actual Price (*n* = 79,102) |
| :---: | :---: |
| ![XGBoost Feature Importance](assets/fig_xgb_feature_importance.png) | ![Out-of-Fold Predictions](assets/fig_oof_predictions.png) |

---

## Model Benchmark (Shared 5-Fold CV, *n* = 79,102)

| Model | CV RMSE (USD) | SE (USD) | Improvement vs. Baseline | Key Tuned Hyperparameters |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost (5 seeds averaged)** | **4.66** | **0.064** | **28.8%** | `trees = 2,000`, `depth = 11`, `mtry = 117`, `lr = 0.0165`, `subsample = 0.806` |
| Ensemble (0.85 XGB + 0.15 RF) | 4.66 | 0.064 | 28.7% | Out-of-fold weight `w_RF = 0.15` |
| XGBoost (single seed) | 4.67 | 0.063 | 28.6% | Two-round space-filling search + ANOVA racing (`30 + 12` configs) |
| Random Forest (100 trees) | 4.81 | 0.066 | 26.5% | `mtry = 60`, `min_n = 2` (racing across 6 configs) |
| Bagging (50 trees) | 4.90 | 0.061 | 25.1% | Unpruned trees, `mtry = p` |
| Linear Regression + Natural Splines | 5.15 | 0.070 | 21.2% | `df = 6` on 7 non-linear continuous features |
| Lasso Regression (L1 + Splines) | 5.16 | 0.069 | 21.1% | `lambda = 0.0001` (20-point log grid) |
| Ridge Regression (L2 + Splines) | 5.21 | 0.070 | 20.2% | `lambda = 0.0001` (20-point log grid) |
| Regression Tree (CART) | 5.30 | 0.063 | 19.0% | `cp = 0.000464` (10-point log grid) |
| Baseline (Null Mean Model) | 6.54 | 0.077 | 0.0% | Training fold mean |

---

## Feature Engineering (338 Features)

All rules, frequency thresholds, and target encodings are estimated strictly on training folds with zero test-set leakage:

| Feature Group | Count | Highlights |
| :--- | :---: | :--- |
| Tags, Categories & Genres | 209 | Frequency-filtered binary indicators (`152` tags, `32` categories, `25` genres) |
| Languages & Platforms | 73 | Supported audio/interface languages (`68`) & OS/platform indicators (`5`) |
| Name, Counts & Reviews | 32 | Title length/patterns (`16`), `log(1+x)` counts (`11`), smoothed review ratios (`5`) |
| Developer / Publisher & Target Encodings | 14 | Catalogue sizes, self-published/missing flags (`6`) + out-of-fold shrunk mean/raw/max/SD encodings (`8`, `m = 10`) |
| Release Date, Owners, Metacritic & Age | 10 | Release age, owner brackets (`4`), Metacritic availability/score (`2`), required age (`1`) |
| **Total** | **338** | Shared across all 9 models on identical 5-fold splits |

---

## Repository Structure

```text
├── src/
│   └── steam_price_pipeline.R   # End-to-end R pipeline (EDA, 338 features, OOF TE, 9 models, ensemble)
├── assets/                      # Publication-grade PNG figures
└── LICENSE
```

---

## Reproducibility

1. Required R packages: `tidyverse`, `tidymodels`, `finetune`, `xgboost`, `ranger`, `glmnet`, `rpart`, `splines`, `lubridate`, `patchwork`, `doParallel`.
2. Place `train.csv` and `test.csv` in the repository root.
3. Run `source("src/steam_price_pipeline.R")` from a clean R session (`use_cache = TRUE` caches CV tuning results in `model_cache/`; set `quick_run <- TRUE` for a fast 8,000-row smoke test).

*Context: Developed as part of a 5-person M.Sc. team project in Machine Learning & Artificial Intelligence at the University of Cologne (WS 2026/27).*
