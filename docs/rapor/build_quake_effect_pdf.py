"""Builds docs/rapor/earthquake_effect_methods.pdf (Nazlı, R5: C5 + C6 methods).

The text lives here; edit it and run:
  python docs/rapor/build_quake_effect_pdf.py
"""
import sys
from pathlib import Path

from reportlab.platypus import Spacer

sys.path.insert(0, str(Path(__file__).parent))
from pdf_style import P, build, bullets, table  # noqa: E402

OUT = Path(__file__).with_name("earthquake_effect_methods.pdf")

story = [
    P("Earthquake Effect: Excess Migration and Return Migration (Methods)", "title"),
    Spacer(1, 4),
    P("BLM4150 Introduction to Social Network Analysis · Group 5 · Fall 2026–2027", "meta"),

    # ------------------------------------------------------------------ 7
    P("7. Earthquake Effect and Error Analysis", "h1"),
    P("This section answers two questions:"),
    bullets([
        "<b>Excess migration (2023).</b> How much of the migration in 2023 would not have happened "
        "without the earthquakes, and between which provinces did it happen?",
        "<b>Return migration (2024–2025).</b> After the earthquake, some people moved back to the "
        "earthquake provinces. Do our forecasting models capture these return flows, or do they "
        "underestimate them? This is the third requirement of our instructor.",
    ]),
    Spacer(1, 4),
    P("Both questions use the forecasting models of Section 6. The idea is simple: a model trained "
      "only on years before the earthquake tells us what migration would normally look like. The "
      "difference between what happened and what the model expected shows the effect of the "
      "earthquake (2023) or the part of the post-earthquake period that the model cannot explain "
      "(2024–2025)."),

    # ------------------------------------------------------------------ 7.1
    P("7.1 Earthquake zone and groups of province pairs", "h2"),
    P("We define the earthquake zone as the 11 provinces declared a disaster area after "
      "6 February 2023: Adana, Adıyaman, Diyarbakır, Elazığ, Gaziantep, Hatay, Kahramanmaraş, Kilis, "
      "Malatya, Osmaniye and Şanlıurfa. Each ordered pair of provinces (origin → destination) is "
      "placed in one group according to whether its origin and destination are in the zone:"),
    table([
        ["Group", "Origin → destination", "Pairs per year"],
        ["Leaving the zone", "zone → outside", "11 × 70 = 770"],
        ["Returning to the zone", "outside → zone", "70 × 11 = 770"],
        ["Within the zone", "zone → zone", "11 × 10 = 110"],
        ["Other", "outside → outside", "70 × 69 = 4,830"],
    ], [4.2, 4.6, 4.0]),
    Spacer(1, 6),
    P("The excess migration analysis (7.4) uses all four groups. The error analysis (7.6) follows our "
      "plan and uses three groups: leaving, returning and other, where the 110 within-zone pairs are "
      "counted in “other”. As a sensitivity check, both analyses are repeated with a wider zone of "
      "17 provinces, which adds the 6 provinces (Batman, Bingöl, Kayseri, Mardin, Niğde, Tunceli) "
      "where some settlements were added to the disaster area in April 2023."),

    # ------------------------------------------------------------------ 7.2
    P("7.2 Expected migration without the earthquake", "h2"),
    P("For every pair of provinces, the expected 2023 flow is the forecast of a model trained on the "
      "years 2009–2019 and 2021–2022. The two shock years, 2020 (pandemic) and 2023 (earthquake), are "
      "never used as training targets. All inputs of the 2023 forecast come "
      "from the 2022 network and the 2022 province data, so they contain no information about the "
      "earthquake."),
    P("Following our plan, we use the two models that do not take past flows as input features: "
      "<b>M1</b> (gravity and network features, predicts the flow) and <b>M4</b> (the same features, "
      "predicts the change from the previous year, which is then added to the 2022 flow). We report "
      "results from both. The model with the lower error in the validation years 2021–2022 is used as "
      "the main model in figures and in the excess migration network."),
    P("This approach also handles a point raised by our exploratory analysis: the earthquake "
      "provinces were already losing population through migration before 2023. Because the model is "
      "trained on these years, the normal outflow is already part of the expected flow. The excess "
      "migration is therefore what comes on top of the usual trend, and the full 2023 net loss of "
      "the zone should not be read as the effect of the earthquake."),

    # ------------------------------------------------------------------ 7.3
    P("7.3 Correcting the expected flows", "h2"),
    P("The models are trained on log(1 + flow), because flows range from zero to tens of thousands. "
      "When a forecast on the log scale is turned back into a number of people, it is too low on "
      "average: the exponential of an average log value is smaller than the average of the values "
      "themselves. This is known as retransformation bias. On synthetic data, our tree models "
      "underestimated total flows by about 10–30 % even in the normal validation years. Without a "
      "correction, every observed flow would look larger than expected, and excess migration would "
      "be overstated."),
    P("We correct the expected flows in two steps, both using only the validation years 2021–2022:"),
    bullets([
        "<b>Model level.</b> For each model, the forecasts are multiplied by one factor so that the "
        "predicted total in 2021–2022 equals the observed total. This calibration by the ratio of "
        "totals follows the idea of Duan's (1983) smearing estimate. It is applied in Section 6 and "
        "stored in the forecasts. The naive model is not corrected, because it is not on the log scale.",
        "<b>Group level.</b> One factor for all pairs does not remove the bias within each group of "
        "pairs. For each model and group <i>g</i>, we therefore compute a second factor:",
    ]),
    P("k<sub>g</sub> = (observed total of group <i>g</i> in 2021–2022) / "
      "(expected total of group <i>g</i> in 2021–2022)", "eq"),
    P("and the corrected expected flow of a pair <i>ij</i> in group <i>g</i> is "
      "Ê<sub>ij</sub> = k<sub>g</sub> × ŵ<sub>ij</sub>, where ŵ<sub>ij</sub> is the model forecast. "
      "This makes the expected total of each group match the observed total of that group in normal "
      "years, which is the same comparison we use in the error analysis (7.6)."),
    P("On synthetic data with a known effect (flows leaving the zone multiplied by 3.5), the "
      "uncorrected forecasts overstated the effect (×4.5). After the model-level correction, the "
      "estimate was already close to the true value (×3.40–3.45), and the group-level step changed it "
      "only a little (×3.45–3.59). We therefore report results with and without the group-level step "
      "(7.7)."),

    # ------------------------------------------------------------------ 7.4
    P("7.4 Excess migration (2023)", "h2"),
    P("For each pair, excess migration is the observed flow minus the expected flow:"),
    P("excess<sub>ij</sub> = O<sub>ij</sub> − Ê<sub>ij</sub>", "eq"),
    P("This follows the approach of Paglino (2024), who estimated excess migration after tropical "
      "storms as observed minus expected migration. A positive value means more people moved from "
      "<i>i</i> to <i>j</i> than expected; a negative value means fewer. We sum the excess by group, "
      "and for each province we compute the excess net migration:"),
    P("excess net<sub>i</sub> = (observed in<sub>i</sub> − observed out<sub>i</sub>) − "
      "(expected in<sub>i</sub> − expected out<sub>i</sub>)", "eq"),
    P("A negative excess net migration means that the province lost more people through migration "
      "than it would have without the earthquake."),

    # ------------------------------------------------------------------ 7.5
    P("7.5 Which pairs are significant, and the excess migration network", "h2"),
    P("Forecasts are never exact, so a small difference between observed and expected flows can be "
      "normal noise. To separate real excess from noise, we look at how large the model's errors are "
      "in normal years:"),
    bullets([
        "For every pair in the validation years 2021–2022, we compute the error on the log scale: "
        "r = log(1 + O) − log(1 + Ê).",
        "Small flows vary more than large flows, so we divide the pairs into five groups of equal size "
        "by the size of their expected flow, and take the 2.5 % and 97.5 % quantiles of the error in "
        "each group.",
        "Each 2023 expectation gets the band of its size group. A pair is significant if its observed "
        "2023 flow is above the band (positive excess) or below it (negative excess).",
    ]),
    Spacer(1, 4),
    P("By construction, 95 % of the pairs in the validation years lie inside the band. In 2023, about "
      "5 % of the pairs in a group that the earthquake did not affect should fall outside it by "
      "chance; we report this share for the “other” group as a check."),
    P("The <b>excess migration network</b> contains only the pairs with significant positive excess. "
      "Its nodes are provinces, its directed edges show where the extra migration went, and the "
      "weight of an edge is the excess number of people. We describe this network by the excess "
      "flowing out of and into each province, and we ask whether people leaving the zone went to the "
      "places where migrants from the zone usually go. For this, we compare each destination's share "
      "of the significant excess from the zone with its share of the zone's outflow in 2022, using "
      "Spearman's rank correlation. The network is also drawn on a map of Türkiye."),

    # ------------------------------------------------------------------ 7.6
    P("7.6 Error analysis in the test years (2024–2025)", "h2"),
    P("All models (naive, M0–M4) are evaluated on 2024 and 2025, which were not used for training. "
      "For each model, year and group we compute:"),
    table([
        ["Measure", "Meaning"],
        ["Mean error (log scale)", "mean of log(1 + forecast) − log(1 + observed); below zero means the "
                                   "model predicts too little"],
        ["Share under-predicted", "share of pairs whose forecast is below the observed flow"],
        ["Total flow error", "(forecast total / observed total) − 1"],
        ["Error relative to normal years",
         "(1 + total flow error in the test year) / (1 + total flow error in 2021–2022) − 1"],
    ], [4.6, 8.2]),
    Spacer(1, 6),
    P("The last measure is the one we interpret. It compares a model's error in a test year with the "
      "error the same model makes for the same group in normal years, so a retransformation bias "
      "that is the same in normal years and in the test year cancels out. For example, if a model underestimates return flows by "
      "10 % in normal years and by 40 % in 2025, the error relative to normal years is "
      "0.6 / 0.9 − 1 ≈ −33 %."),
    P("We test three expectations from our plan:"),
    bullets([
        "<b>H1.</b> Return flows to the zone are underestimated in 2024 and 2025, because the models "
        "learned from years in which no such return took place.",
        "<b>H2.</b> Errors are larger in 2024 than in 2025. The 2024 forecast uses 2023 as its "
        "previous year, so the shock enters the inputs.",
        "<b>H3.</b> Models that use past flows (M2, M3) carry the 2023 outflow into 2024 and "
        "overestimate leaving the zone more than models without past flows (M1, M4).",
    ]),
    Spacer(1, 4),
    P("For H2 we compare each model's error in 2024 with its error in 2025; for H3 we compare the "
      "average error of M2 and M3 with that of M1 and M4. We also show the error of the return flow "
      "to each earthquake province separately, and list the pairs with the largest misses."),

    # ------------------------------------------------------------------ 7.7
    P("7.7 Checks and sensitivity analyses", "h2"),
    bullets([
        "<b>Synthetic data.</b> Before the real data were available, we ran the whole pipeline on "
        "synthetic data with a known shock (flows leaving the zone multiplied by 3.5 in 2023). The "
        "method estimated ×3.4–3.6, and groups without a shock stayed close to ×1.",
        "<b>Wider zone.</b> All results are repeated with 17 provinces instead of 11.",
        "<b>Algorithm.</b> The main results use XGBoost; Random Forest is used as a check.",
        "<b>Group-level correction.</b> Results without the group-level step are reported to show "
        "how much it changes the estimates.",
    ]),

    # ------------------------------------------------------------------ 7.8
    P("7.8 Limitations", "h2"),
    bullets([
        "<b>Registration data.</b> Our data are changes of registered address. Some survivors moved "
        "without updating their address, some moved only for a short time, and part of the population "
        "loss in the zone is loss of life, not migration. Excess migration therefore refers to "
        "registered moves only.",
        "<b>The counterfactual is a model.</b> The expected flow assumes that, without the "
        "earthquake, 2023 would have followed the relations the model learned from the years before. Other "
        "events in 2023 that changed migration would also appear as excess.",
        "<b>The validation years are used several times.</b> The years 2021–2022 are used for "
        "tuning the models, for the calibration factors and for the significance band. This can make "
        "the band slightly too narrow. In addition, the validation forecasts come from the model "
        "trained on 2009–2019, while the 2023 forecasts come from the model retrained on 2009–2019 "
        "and 2021–2022.",
        "<b>Pairs are not independent.</b> The band is set pair by pair, and flows of the same "
        "province are related, so the number of significant pairs should be read as a description, "
        "not as a formal test.",
        "<b>Only two test years.</b> Both 2024 and 2025 follow the earthquake, so the error analysis "
        "describes the post-earthquake period and does not show how the models perform in normal "
        "years.",
    ]),

    # ------------------------------------------------------------------ results
    P("7.9 Results", "h2"),
    P("[To be added when the forecasts on the real data are ready.] Planned content: table of "
      "observed, expected and excess flows by group; excess net migration of the 11 provinces; the "
      "excess migration network (map) and its main destinations with the Spearman correlation; "
      "test-year errors by group with H1–H3; return-flow errors by province.", "todo"),

    # ------------------------------------------------------------------ refs
    P("References (cited in this section)", "h1"),
    *[P(r, "ref") for r in [
        "Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. <i>Journal of "
        "the American Statistical Association, 78</i>(383), 605–610. "
        "https://doi.org/10.1080/01621459.1983.10478017",
        "Paglino, E. (2024). Estimating excess migration associated with tropical storms in the USA "
        "1990–2010. <i>Population and Environment, 46</i>(2), 11. "
        "https://doi.org/10.1007/s11111-024-00452-9",
    ]],
]

build(OUT, story, "Group 5 · Earthquake Effect (Methods) · Draft",
      "Earthquake Effect: Excess Migration and Return Migration (Methods)")
print("->", OUT)
