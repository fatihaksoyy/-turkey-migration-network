# Network Structure and Metrics (draft)

Ömer Semih Uzun (R2) · code: `src/backbone.py`, `src/metrics.py`, `notebooks/01_omer_eda.ipynb`, `notebooks/02_omer_network_time.ipynb`

## 1. Network definition

- **Nodes:** Türkiye's 81 provinces. There is a single node type, so the network is **homogeneous**.
- **Edges:** a directed edge u → v for every ordered pair of provinces. Its weight is the number of people whose registered residence moved from u to v in that year (TÜİK, Address-Based Population Registration System).
- **Snapshots:** one network per year, 2008–2025 (18 networks, 6,480 ordered pairs each).

The raw network is almost complete. Its density is between 0.997 and 1.000 in every year: nearly every province sends at least one migrant to every other province. The flows, however, are very uneven. In 2025 the largest 5% of edges carry 49.5% of all migrants and the largest 10% carry 64.4%; the median flow is 104 people while the largest (İstanbul → Kocaeli) is 23,723.

Because the network is complete, path-based measures (shortest paths, betweenness, closeness, clustering) are meaningless on the raw graph: every province is one step from every other. We therefore extract a backbone.

## 2. Backbone extraction: directed disparity filter

We use the disparity filter of Serrano, Boguñá and Vespignani (2009). For an edge i → j with weight w:

- out side: p = w / s_out(i), α_out = (1 − p)^(k_out(i) − 1)
- in side: p = w / s_in(j), α_in = (1 − p)^(k_in(j) − 1)

where s is the node strength and k its degree. α is the probability of observing a share at least this large if the province distributed its migrants uniformly at random. An edge is kept if it is significant for the sender **or** the receiver (min(α_out, α_in) < 0.05).

The OR rule matters: about 430 edges per year are significant only for the sender and about 415 only for the receiver; only about 125 are significant on both sides. Using one side alone would drop roughly half of the backbone.

| | α = 0.05 | α = 0.01 |
|---|---|---|
| Edges kept per year | 711–738 (~11%) | 442–483 (~7%) |
| Share of migrants carried, 2008 | 69.0% | 59.5% |
| Share of migrants carried, 2025 | 62.7% | 52.3% |

Every year all 81 provinces remain in a single strongly connected component. Both thresholds show the same trend, so our conclusions do not depend on the choice of α. We use α = 0.05 in the rest of the project.

## 3. Metrics

| Metric | Graph | Notes |
|---|---|---|
| In/out strength, net migration | full weighted | net = in − out; sums to 0 every year |
| PageRank | full weighted | d = 0.85, weight = flow |
| Betweenness, closeness | backbone | distance = mean flow / flow (stronger edge = shorter) |
| In/out degree, clustering | backbone | |
| Cosine similarity (pairs) | full weighted | migration profile = outgoing + incoming flows, the pair's own columns excluded |
| Reciprocity (pairs) | full weighted | min(w_uv, w_vu) / max(w_uv, w_vu) |

All metrics are computed for every year and stored in `features/node_metrics.csv` and `features/pair_metrics.csv`. The forecasting models use them with a one-year lag.

## 4. Findings

**A star-shaped national structure.** İstanbul receives a significant edge from all 80 other provinces and Ankara from 73–75. İstanbul's betweenness is about 0.96 in every year, while 72 of the 81 provinces have betweenness 0. Migration flows through one dominant hub; a few regional centres (İzmir, Antalya, Bursa, Gaziantep, Konya) connect their neighbourhoods.

**İstanbul's weight is slowly decreasing.** Its PageRank peaked at 0.157 in 2011 and fell to 0.119 in 2025. The other hubs (Ankara ≈ 0.06, İzmir ≈ 0.04) are almost constant. Together with the falling backbone share (69% → 63%), this suggests that migration has become more spread out.

**The structure is very stable.** Consecutive backbones share 81–91% of their edges (Jaccard) and the PageRank ranking correlates at 0.94–0.99 (Spearman). Therefore the previous year's network is a strong predictor of the next, which is why the lagged flow dominates the forecasting models (Section [Forecasting]).

**The 2023 earthquake broke the regional pattern.** The 11 earthquake provinces were already losing population before 2023 (on average −62.7 thousand per year in 2008–2019 and 2021–2022). In 2023 the net loss was −293.1 thousand, 4.7 times this average. In the backbone, Hatay's significant outgoing edges rose from 10 in 2022 to 28 in 2023; 18 of them were new destinations in western and central Anatolia (Aydın, Denizli, Eskişehir, Konya, Muğla, Kayseri, …). Malatya went from 5 to 11. In 2024 Hatay was back to 8 edges. The lowest backbone overlap of the whole period is 2023 → 2024 (Jaccard 0.81): the network changed once when people left and again when the usual routes returned. In 2025 Hatay (+6,364), Kahramanmaraş (+3,462), Malatya (+3,085) and Gaziantep (+7,122) had positive net migration, consistent with return migration.

**Similar provinces.** By cosine similarity of migration profiles, the provinces most similar to Hatay are Adana, Mersin and Kahramanmaraş (≈ 0.93): the earthquake region also forms a block in migration behaviour.

## 5. Limitations

- Registered address changes, not actual moves: temporary moves after the earthquake may not be recorded, and some people may register late.
- Some small provinces show a large inflow followed by an equally large outflow the next year (e.g. Çankırı 2018–2019, Bayburt 2016–2017). Their cause is not verified; they are examined in the anomaly analysis.
- Betweenness is zero for most provinces, so it carries little information as a model feature on its own.

## Figures

- `figures/eda_yillik_toplam.png` – yearly total migration
- `figures/eda_akis_dagilimi.png` – flow distribution and concentration
- `figures/eda_deprem_illeri.png` – earthquake provinces: inflow, outflow, intra-region moves
- `figures/time_backbone_boyut.png` – backbone size, α = 0.05 vs 0.01
- `figures/time_kararlilik.png` – year-to-year stability
- `figures/time_pagerank_merkezler.png` – PageRank of hub provinces
- `figures/time_deprem_bb_derece.png` – backbone degree of earthquake provinces

## Reference

Serrano, M. Á., Boguñá, M., & Vespignani, A. (2009). Extracting the multiscale backbone of complex weighted networks. *Proceedings of the National Academy of Sciences, 106*(16), 6483–6488.
