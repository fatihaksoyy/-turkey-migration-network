# 6. Forecasting Models and Ablation Study (draft)

*Editor's note: written by Ayşe Nur Çetin (R4). The methods are complete; results will be filled in once the full data is in (14–16 Dec). Places marked `[..]` are still empty. The section number follows the outline in the introduction and will be fixed when the report is merged.*

## 6.1 Aim

This section answers two questions. First, how well can next year's migration flow between two provinces be forecast from the previous year's data? Second, do features derived from the network structure (centralities, the backbone, similarity, communities) carry information beyond a classical gravity model and beyond the previous year's flow itself? The second question follows the instructor's advice that the previous year's edge weight should not overshadow the network metrics, and that models with and without past flows should be compared.

## 6.2 Data and feature table

Each row is a year *t* and an ordered pair of provinces (*i* → *j*). With 81 provinces there are 81 × 80 = 6,480 pairs per year, so the target years 2009–2025 give about 110,000 rows. Zero flows are written explicitly.

**Targets**
- `y_log = log(1 + w_t)`: the level of the flow (naive baseline, M0–M3).
- `y_change = log(1 + w_t) − log(1 + w_{t−1})`: the change in the flow (M4). The prediction is converted back to the level scale by adding `log(1 + w_{t−1})`, so all models are compared on the same scale.

**Feature groups.** All features come from year *t*−1. The only exception is the flow two years earlier (`lag2`).

| Group | Features | Source |
|---|---|---|
| Gravity | log population (*i*, *j*), log distance, contiguity, log relative GDP per capita (*i*, *j*), NUTS-2 unemployment (*i*, *j*) with a missing-data flag, previous-year shock flag | nodes.csv, distances.csv |
| Network | for *i* and *j*: in-/out-strength, net migration, PageRank, betweenness, closeness, backbone in-/out-degree, backbone clustering coefficient; for the pair: backbone membership, cosine similarity, reciprocity, same Leiden community | node_metrics.csv, pair_metrics.csv |
| Past flow | log(1 + w_{t−1}), log(1 + w_{t−2}), reverse flow log(1 + w_{t−1}(*j* → *i*)) | edges.csv |

Section 4 explains which graph each network metric is computed on. Strength and PageRank use the full weighted network; path-based metrics use the disparity filter backbone.

**Relative GDP per capita.** Provincial GDP per capita is published in current TL, so inflation alone multiplies it several times over the study period (Adana: 59,850 TL in 2021, 488,175 TL in 2025). Tree models cannot extrapolate beyond the values seen in training, so with the raw value every test-year province would look richer than any training-year province. We therefore use the log ratio of a province's GDP per capita to the population-weighted Turkey average of the same year. On the real data (comparison run with a single hyperparameter setting) this lowered the test RMSE (log scale) of the gravity-only XGBoost model (M0) from 0.515 to 0.438 and that of PPML from 0.687 to 0.651.

**Unemployment.** TÜİK's regional unemployment series starts in 2014 and is available at province level only for 2022–2025. We use the NUTS-2 value for every year (each province takes the value of its region). The years 2008–2013 have no data and were filled with the 2014 value in `nodes.csv`; we set them back to missing and add a flag (`unemp_missing`). XGBoost handles missing values directly, while RF and PPML use the training median, and the flag lets them tell the imputed years apart.

**Previous-year shock flag.** It equals 1 for 2021 (*t*−1 = 2020, pandemic) and 2024 (*t*−1 = 2023, earthquake). This tells the model that the lagged features come from an unusual year.

**Preventing data leakage**
- No information from year *t* enters the features. All node, pair and network features are joined from the *t*−1 network. A check in the code (`check_no_leakage`) confirms that the lagged flow really belongs to year *t*−1.
- Missing values are filled with medians of the training years only (for RF; XGBoost handles missing values itself).
- Province or pair identifiers are never used as features.
- Earthquake flags are not model inputs; they are used only to group the errors in Section 7.

## 6.3 Time splits

| Stage | Training | Evaluation | Purpose |
|---|---|---|---|
| Tuning | 2009–2019 | 2021–2022 (validation) | Choosing hyperparameters |
| Refit | 2009–2019 + 2021–2022 | – | With the chosen hyperparameters |
| Test | – | 2024–2025 | Reported performance |
| Shock year 2020 | – | 2020 (tuning model) | "No-pandemic" expectation |
| Shock year 2023 | – | 2023 (refitted model) | "No-earthquake" expectation (Section 7) |

As in the project proposal, 2020 (pandemic) and 2023 (earthquake) are treated as shock years and are never used as training targets. They are used only as inputs (*t*−1) for the following year; the previous-year shock flag on the 2021 and 2024 rows tells the model so.

For both shock years the model produces an "expected" flow based on the patterns of normal years. The 2020 forecast comes only from the model trained up to 2019, so it has not seen any later year. For 2023, the difference between observed and expected flows is the basis of excess migration (Paglino, 2024); for 2020 it shows the effect of the pandemic.

**Sensitivity analysis.** We also run an alternative in which 2020 is used for training like a normal year (`--include-2020`). If both versions give similar results, the findings do not depend on this design choice.

## 6.4 Models and ablation design

| Model | Features | Target | Algorithm |
|---|---|---|---|
| Naive | ŵ_t = w_{t−1} | – | – |
| M0 | Gravity | level | PPML (Poisson GLM), XGBoost, RF |
| M1 | Gravity + network | level | XGBoost, RF |
| M2 | Gravity + past flow | level | XGBoost, RF |
| M3 | Gravity + network + past flow | level | XGBoost, RF |
| M4 | Gravity + network | change | XGBoost, RF |

**How to read the contribution of the network**
- M1 vs M0: without past flows, what do network features add to gravity?
- M4 vs naive: can the network structure explain how flows change?
- M3 vs M2: once past flows are included, does the network still add anything? This is exactly the comparison the instructor's advice is about.

**Backbone membership and the past flow.** M1 and M4 contain no lagged flow, but the pair feature `in_backbone` comes close to one: a link stays in the *t*−1 backbone when its flow is large relative to the province's other flows. If M1 beats M0 mainly through this feature, the gain is really a past-flow effect. We therefore also run M1 and M4 without `in_backbone` (`--drop in_backbone`, results in `results/no_backbone/`). In the tuned run on the real data, the test RMSE of M1 XGBoost rose from 0.374 to 0.385 without it (M0: 0.421), and M4 XGBoost even improved slightly (0.445 → 0.427). `in_backbone` takes about 12% of the SHAP importance of M1 (fourth, after the two populations and distance); without it, out-strength, cosine similarity and PageRank take its place. Most of the network gain over the gravity model thus remains, so it is not merely a hidden past-flow effect.

**Gravity baseline.** Zero flows make log-linear OLS biased, so the baseline is a Poisson pseudo-maximum-likelihood (PPML) model (Santos Silva & Tenreyro, 2006), fitted as a Poisson GLM in statsmodels. It is cross-checked against the gravity model in Section 5.

**Hyperparameter tuning**
- XGBoost: tree depth {4, 6, 8} × learning rate {0.05, 0.1}; the number of trees is set by early stopping on the validation error.
- RF: minimum samples per leaf {2, 10} × feature fraction {0.33, 0.6}; 300 trees.
- Selection criterion: RMSE on the log scale in the validation years.

**Correction when converting back to counts.** XGBoost and RF are trained on log(1 + w), so they predict a mean on the log scale. When this prediction is converted back to a count with the exponential function, it falls below the true mean (Jensen's inequality; *retransformation bias*). On synthetic test data this made predicted totals 12–24% too low even in normal years. To correct it, a factor is computed for each model on the validation years (2021–22):

S = Σ(1 + w) / Σ exp(ŷ),  ŵ = S · exp(ŷ) − 1

This is a ratio-of-totals calibration inspired by the smearing estimate of Duan (1983). It is not the same method: Duan averages the exponentiated training residuals, while we take the ratio of observed to predicted totals in the validation years. The factor makes the predicted and observed totals equal in the validation years. Validation years are used instead of training years because tree models overfit the training years, where their errors look smaller than they are. PPML models the count directly and the naive baseline is already a count, so no correction is applied to them.

The corrected count is stored in the `y_pred_flow` column of `predictions.csv`. All raw-scale calculations (CPC, MAE on the largest 5%, totals, excess migration in Section 7) use this column. Log-scale metrics (RMSE, MAE, R², Spearman) are not affected. Without this correction the expected flows for 2023 would be too low, and excess migration would look larger than it is.

## 6.5 Evaluation metrics

- **RMSE, MAE and R²** on the log(1 + w) scale: overall error and share of variance explained.
- **CPC** (Common Part of Commuters) on the raw scale: 2·Σ min(T, T̂) / (ΣT + ΣT̂). The standard metric for flow prediction; 1 means a perfect forecast.
- **Spearman ρ**: how well the ranking of pairs within a year is predicted (averaged over years).
- **MAE on the largest 5% of pairs**, raw scale: the absolute error on the largest flows (e.g. links to Istanbul).
- **Total ratio** (Σŵ / Σw): predicted total divided by observed total; a check for bias on the raw scale.

Raw-scale metrics (CPC, MAE on the largest 5%, total ratio) are computed with the corrected count `y_pred_flow`.

## 6.6 Results

*[Real data, tuned run of 11 Dec 2026. The Leiden community feature (`same_comm_leiden`) is still empty; the table will be updated once `communities.csv` arrives. Validation scores are in `results/ablation.csv`.]*

Table X. Ablation results (test, 2024–2025)

| Model | Algorithm | RMSE (log) | MAE (log) | R² (log) | CPC | Spearman ρ | MAE, largest 5% |
|---|---|---|---|---|---|---|---|
| Naive | – | 0.393 | 0.280 | 0.916 | 0.876 | 0.960 | 999 |
| M0 | PPML | 0.651 | 0.533 | 0.769 | 0.755 | 0.894 | 1,935 |
| M0 | XGBoost | 0.421 | 0.326 | 0.903 | 0.862 | 0.944 | 918 |
| M0 | RF | 0.396 | 0.302 | 0.914 | 0.875 | 0.948 | 804 |
| M1 | XGBoost | 0.374 | 0.291 | 0.923 | 0.878 | 0.961 | 808 |
| M1 | RF | 0.374 | 0.287 | 0.923 | 0.879 | 0.955 | 777 |
| M2 | XGBoost | 0.379 | 0.297 | 0.922 | 0.838 | 0.975 | 1,197 |
| M2 | RF | 0.341 | 0.266 | 0.936 | 0.857 | 0.976 | 1,101 |
| M3 | XGBoost | 0.355 | 0.279 | 0.931 | 0.861 | 0.977 | 1,005 |
| M3 | RF | 0.335 | 0.260 | 0.939 | 0.868 | 0.977 | 1,012 |
| M4 | XGBoost | 0.445 | 0.334 | 0.892 | 0.819 | 0.965 | 1,562 |
| M4 | RF | 0.484 | 0.361 | 0.872 | 0.793 | 0.963 | 1,901 |

Figure X. SHAP summary plots for the M1 and M3 XGBoost models (test 2024–25).

*Checklist for the interpretation (editor's note, to be removed):*
- [ ] Do past flows (M2) beat the naive baseline? For migration flows, w_{t−1} is a very strong baseline.
- [ ] In M3, does `lag1_log` dominate the SHAP ranking and push the network features into the background? (This was clearly visible in the trial with synthetic data.)
- [ ] Is the gain of M1 over M0 meaningful? Which network features stand out (PageRank, backbone membership, cosine similarity)?
- [ ] Do errors grow in the 2024 test year (*t*−1 = 2023)? Link this to the error analysis in Section 7.
- [ ] Do training with and without 2020 (sensitivity analysis) give similar results?
- [ ] Does M1 keep its gain over M0 without `in_backbone`? Report both rows in the ablation table.
- [ ] Betweenness is 0 for most provinces, so its importance may be low.

## 6.7 Limitations

- Registration data may not fully reflect actual moves (earthquake survivors who did not update their address, temporary moves).
- Unemployment is regional (NUTS-2), not provincial, and missing for 2008–2013 (the targets 2009–2014). Within a region all provinces share the same value.
- The validation years 2021–22 are used for hyperparameter selection, early stopping and the retransformation factor. Validation scores are therefore slightly optimistic (the total ratio there is 1 by construction); performance should be judged on the 2024–25 test scores.
- The test period has only two years, and both are unusual post-earthquake years. The results cannot be generalised directly to "normal" years, so the validation scores (2021–22) should be reported alongside them.

## References (cited in this section)

- Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605–610.
- Paglino, E. (2024). Excess migration after tropical storms. *Population and Environment*. https://doi.org/10.1007/s11111-024-00452-9 *(editor's note: check the full title on the DOI page)*
- Robinson, C., & Dilkina, B. (2018). A machine learning approach to modeling human migration. *COMPASS '18*, Article 30. https://doi.org/10.1145/3209811.3209868
- Santos Silva, J. M. C., & Tenreyro, S. (2006). The log of gravity. *The Review of Economics and Statistics*, 88(4), 641–658.
- Serrano, M. Á., Boguñá, M., & Vespignani, A. (2009). Extracting the multiscale backbone of complex weighted networks. *PNAS*, 106(16), 6483–6488. https://doi.org/10.1073/pnas.0808904106
- Zipf, G. K. (1946). The P1P2/D hypothesis: On the intercity movement of persons. *American Sociological Review*, 11(6), 677–686. https://doi.org/10.2307/2087063
