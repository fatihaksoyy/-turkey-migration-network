"""Builds docs/rapor/intro_related_work_ethics.pdf (Nazlı, R5).

The text lives here; edit it and run:
  python docs/rapor/build_intro_ethics_pdf.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).with_name("intro_related_work_ethics.pdf")
FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Arial", FONTS / "arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", FONTS / "arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", FONTS / "ariali.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", FONTS / "arialbi.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold",
                              italic="Arial-Italic", boldItalic="Arial-BoldItalic")

INK, MUTED, ACCENT = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#1f3a5f")
S = {
    "title": ParagraphStyle("title", fontName="Arial-Bold", fontSize=16, leading=20, textColor=ACCENT),
    "meta": ParagraphStyle("meta", fontName="Arial", fontSize=9.5, leading=13, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName="Arial-Bold", fontSize=13, leading=17, textColor=ACCENT,
                         spaceBefore=14, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Arial-Bold", fontSize=11, leading=14, textColor=INK,
                         spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Arial", fontSize=10.5, leading=15, textColor=INK,
                           alignment=TA_JUSTIFY, spaceAfter=7),
    "ref": ParagraphStyle("ref", fontName="Arial", fontSize=9.5, leading=13, textColor=INK,
                          leftIndent=14, firstLineIndent=-14, spaceAfter=5),
    "note": ParagraphStyle("note", fontName="Arial-Italic", fontSize=9, leading=12, textColor=MUTED,
                           spaceBefore=6),
}

V = "<super>*</super>"  # figure still to be checked against our own data


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return ListFlowable([ListItem(P(t), leftIndent=14, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=14, bulletFontName="Arial")


story = [
    P("Interprovincial Migration in Türkiye: Introduction, Related Work and Ethics", "title"),
    Spacer(1, 4),
    P("BLM4150 Introduction to Social Network Analysis · Group 5 · Fall 2026–2027<br/>"
      "Section author: Nazlı Can Gürbüz · Draft of 10 December 2026", "meta"),

    # ------------------------------------------------------------------ 1
    P("1. Introduction", "h1"),
    P("People change their province of residence for work, education, family and safety. "
      "Taken together, these moves form a network between Türkiye's 81 provinces. Each province is a "
      "node, and the number of people who move from one province to another in a year is the weight "
      "of a directed edge between them. This network shows more than individual decisions: it shows "
      "where economic opportunities are concentrated, which regions are tied to each other, and how "
      "large shocks affect society."),
    P("In recent years the network was hit by two large shocks. In 2020 the COVID-19 pandemic "
      "temporarily changed mobility. On 6 February 2023 the Kahramanmaraş earthquakes directly "
      f"affected 11 provinces. In 2023, 3,450,953 people moved between provinces, a record high{V}. "
      f"In the same year the 11 earthquake provinces lost 293,121 people through net migration{V}. "
      f"Most of this loss came from Hatay (−127,179), Malatya (−68,207), Kahramanmaraş (−50,537) and "
      f"Adıyaman (−25,078){V}. By 2025, net migration had turned positive again in some of these "
      f"provinces (Hatay +6,364, Kahramanmaraş +3,462, Malatya +3,085){V}, which suggests that part "
      "of the people who left after the earthquake started to return."),
    P("However, not all of the 2023 loss can be attributed to the earthquake. The earthquake provinces "
      f"were already losing population through migration before 2023: the 2023 loss is about 5.2 times "
      f"their yearly average for 2008–2022{V}, which corresponds to an average loss of about 56,000 "
      "people per year. In our sample data, the net loss of the 11 provinces in 2022 was about 70,000. "
      "To measure the effect of the earthquake, we therefore need to ask: how much migration would we "
      "have expected from these provinces if the earthquake had not happened?"),
    P("<b>Problem.</b> Classical network measures (centrality, communities, density) can describe the "
      "structure of this network. They cannot forecast how flows will change next year, and they "
      "cannot separate the effect of a disaster from the normal migration trend. Classical gravity "
      "models, on the other hand, explain where migrants go using population and distance, but they "
      "do not use information from the network structure."),
    P("<b>Objective.</b> We combine network analysis and machine learning to answer three questions:"),
    bullets([
        "<b>Network structure.</b> Which provinces act as hubs, communities and bridges in the "
        "migration network between 2008 and 2025, and how did this structure change after the 2020 "
        "and 2023 shocks?",
        "<b>Forecasting.</b> Do features derived from the previous year's network help forecast "
        "next year's flow between two provinces, beyond a classical gravity model and beyond the "
        "previous year's flow itself?",
        "<b>Earthquake effect.</b> How far do the observed 2023 flows differ from the flows a model "
        "trained only on pre-earthquake years expects (excess migration)? Does the model capture the "
        "return migration in 2024 and 2025?",
    ]),
    Spacer(1, 4),
    P("<b>Contributions.</b> The closest study is Gürsoy and Badur (2022), who analysed Türkiye's "
      "internal migration network for 2008–2020 but did not forecast flows. Our contributions are: "
      "(i) extending the analysis to 2021–2025, which covers the earthquake and its aftermath; "
      "(ii) measuring directly, with an ablation study, how much network features add to forecasts; "
      "(iii) estimating excess migration for every pair of provinces and analysing it as a network of "
      "its own; and (iv) using the model's errors in 2024–2025 to study return migration."),
    P("<b>Structure of the report.</b> Section 2 reviews related work. Section 3 describes the data. "
      "Section 4 covers the network structure and metrics, Section 5 the communities, Section 6 the "
      "forecasting models and the ablation study, Section 7 the earthquake effect and error analysis, "
      "and Section 8 anomaly detection. Ethics and limitations are discussed in Section 9 and "
      "conclusions in Section 10. <i>(Section numbers will be fixed when the report is merged.)</i>"),

    # ------------------------------------------------------------------ 2
    P("2. Related Work", "h1"),
    P("2.1 Migration networks", "h2"),
    P("Studies that treat migration as a network model the flows between countries or regions as a "
      "directed, weighted graph and examine its topology. Fagiolo and Mastrorillo (2013) studied the "
      "topological properties of the international migration network and modelled them. Charyyev and "
      "Gunes (2019) analysed the internal migration network of the United States with complex network "
      "methods; they extracted the network backbone with the disparity filter and compared it with a "
      "gravity model. This is the study closest to our design."),
    P("For Türkiye, Gürsoy and Badur (2022) analysed the interprovincial migration network for "
      "2008–2020 using network analysis and latent space representations. Their work includes backbone "
      "extraction, embeddings and community detection, but it does not forecast future flows, and the "
      "2023 earthquake falls outside its period."),
    P("2.2 Network backbone", "h2"),
    P("The interprovincial migration network is almost complete: nearly every province sends at least "
      "a few people to every other province. In such a network, topological measures such as shortest "
      "paths, betweenness and clustering become meaningless. Serrano, Boguñá and Vespignani (2009) "
      "proposed the disparity filter, which compares each node's edge weights with a random "
      "distribution and keeps only the edges that are statistically significant. Coscia and Neffke "
      "(2017) proposed an alternative for noisy data (the noise-corrected backbone), which we use as an "
      "optional comparison."),
    P("2.3 Gravity models and migration forecasting", "h2"),
    P("The gravity model assumes that the flow between two places grows with their populations and "
      "shrinks with the distance between them. The idea goes back to Zipf's (1946) P1P2/D hypothesis. "
      "Santos Silva and Tenreyro (2006) showed that estimating the gravity model in log-linear form is "
      "biased when there are zero flows and the variance is not constant, and proposed Poisson "
      "pseudo-maximum likelihood (PPML) instead. For this reason our baseline model is PPML."),
    P("Robinson and Dilkina (2018) modelled migration flows with machine learning and showed that "
      "tree-based methods can outperform gravity models. Their models did not use past flows as a "
      "feature. Migration flows, however, are very persistent from year to year, so last year's flow is "
      "a very strong baseline. This is why our ablation study compares models with and without past "
      "flows separately."),
    P("2.4 Migration after disasters and excess migration", "h2"),
    P("One way to measure how a disaster affects migration is to compare the observed migration with "
      "the migration that would have been expected without the disaster. Paglino (2024) estimated "
      "excess migration after tropical storms in the United States between 1990 and 2010 using "
      "Bayesian hierarchical models. The study found that excess migration after storms is rare and is "
      "significant only after the most destructive storms. We follow the same logic: we take the 2023 "
      "forecast of a model trained on pre-earthquake years as the expected migration, and compute the "
      "difference between observed and expected flows for every pair of provinces."),
    P("2.5 Research gap", "h2"),
    P("Existing network studies of internal migration in Türkiye end in 2020 and do not forecast. "
      "Migration forecasting studies do not measure separately how much the network structure "
      "contributes. Studies of excess migration after disasters do not analyse the result as a "
      "network. Our project brings these three lines together, using the 2023 earthquakes in Türkiye "
      "as the case."),

    # ------------------------------------------------------------------ 3
    P("3. Ethics", "h1"),
    P("<b>Nature of the data.</b> We use official statistics produced by the Turkish Statistical "
      "Institute (TÜİK) from the Address Based Population Registration System (ADNKS), aggregated at "
      "province level. The data contain no information about individuals: each value is the number of "
      "people who moved from one province to another in a year. Under Article 13 of the Turkish "
      "Statistics Law No. 5429, TÜİK suppresses small cells that could identify individuals before "
      "publishing. Article 28(1)(b) of the Personal Data Protection Law No. 6698 (KVKK) excludes "
      "anonymised official statistics from its scope. Ethics board approval is therefore not required "
      "for this study."),
    P("<b>Citing the sources.</b> All tables and figures carry the note “Source: TÜİK, Internal "
      "Migration Statistics”. Road distances come from the General Directorate of Highways (KGM). "
      "The MIT-licensed data repository of Gürsoy and Badur (2022) is used only to cross-check our "
      "2008–2020 data; their code is not used."),
    P("<b>Sensitivity about the disaster area.</b> Part of the population loss in the earthquake "
      "provinces is loss of life, not migration, and registration data do not always separate the two. "
      "We therefore use “migration” and “excess migration” only for changes of registered address, and "
      "we take care not to present deaths as migration when interpreting the results."),
    P("<b>No conclusions about individuals.</b> Our findings are at province level. The migration "
      "pattern of a province does not tell us anything about the decisions or characteristics of the "
      "individuals who live there (ecological fallacy)."),
    P("<b>Limitations.</b> ADNKS records may not reflect actual moves exactly. Some earthquake "
      "survivors lived in another province without updating their address, and some moved only "
      "temporarily, so 2023 migration may look different in the records than in reality. We define the "
      "earthquake area as the 11 officially declared provinces, and run a sensitivity analysis with a "
      "wider definition of 17 provinces that adds the 6 provinces partly included in the disaster area "
      "in April 2023."),

    # ------------------------------------------------------------------ refs
    P("References", "h1"),
    *[P(r, "ref") for r in [
        "Charyyev, B., &amp; Gunes, M. H. (2019). Complex network of United States migration. "
        "<i>Computational Social Networks, 6</i>, 1. https://doi.org/10.1186/s40649-019-0061-6",
        "Coscia, M., &amp; Neffke, F. M. H. (2017). Network backboning with noisy data. "
        "<i>arXiv:1701.07336</i>.",
        "Fagiolo, G., &amp; Mastrorillo, M. (2013). International migration network: Topology and "
        "modeling. <i>Physical Review E, 88</i>(1), 012812. https://doi.org/10.1103/PhysRevE.88.012812",
        "Gürsoy, F., &amp; Badur, B. (2022). Investigating internal migration with network analysis and "
        "latent space representations: An application to Turkey. <i>Social Network Analysis and Mining, "
        "12</i>, 150. https://doi.org/10.1007/s13278-022-00974-w",
        "Paglino, E. (2024). Estimating excess migration associated with tropical storms in the USA "
        "1990–2010. <i>Population and Environment, 46</i>(2), 11. "
        "https://doi.org/10.1007/s11111-024-00452-9",
        "Robinson, C., &amp; Dilkina, B. (2018). A machine learning approach to modeling human migration. "
        "In <i>Proceedings of the 1st ACM SIGCAS Conference on Computing and Sustainable Societies "
        "(COMPASS ’18)</i> (pp. 1–8). https://doi.org/10.1145/3209811.3209868",
        "Santos Silva, J. M. C., &amp; Tenreyro, S. (2006). The log of gravity. <i>The Review of "
        "Economics and Statistics, 88</i>(4), 641–658. https://doi.org/10.1162/rest.88.4.641",
        "Serrano, M. Á., Boguñá, M., &amp; Vespignani, A. (2009). Extracting the multiscale backbone of "
        "complex weighted networks. <i>PNAS, 106</i>(16), 6483–6488. "
        "https://doi.org/10.1073/pnas.0808904106",
        "Zipf, G. K. (1946). The P1P2/D hypothesis: On the intercity movement of persons. "
        "<i>American Sociological Review, 11</i>(6), 677–686. https://doi.org/10.2307/2087063",
        "TÜİK. <i>Internal Migration Statistics, 2023, 2024, 2025</i> (press releases).",
        "Turkish Statistics Law No. 5429, Articles 13–14. Personal Data Protection Law No. 6698, "
        "Article 28.",
    ]],
    P(f"{V} Figures marked with an asterisk are taken from news reports of TÜİK press releases. "
      "They will be checked against our own data before the final version.", "note"),
]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 8.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2.2 * cm, 1.3 * cm, "Group 5 · Introduction, Related Work and Ethics · Draft")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.3 * cm, str(doc.page))
    canvas.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                  topMargin=2 * cm, bottomMargin=2 * cm,
                  title="Introduction, Related Work and Ethics", author="Nazlı Can Gürbüz"
                  ).build(story, onFirstPage=footer, onLaterPages=footer)
print("->", OUT)
