
import json
from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                KeepTogether, ListFlowable, ListItem)

OUT = Path("outputs"); R = json.load(open(OUT / "results.json"))
tm, trm, comp = R["test_metrics"], R["train_metrics"], R["comparison"]
K = 1e5

ss = getSampleStyleSheet()
base = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13.2, spaceAfter=5)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=13, leading=16, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#1a365d"))
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=colors.HexColor("#1a365d"), spaceAfter=2)
sub = ParagraphStyle("s", parent=base, fontSize=10.5, textColor=colors.HexColor("#4a5568"), spaceAfter=8)
cap = ParagraphStyle("c", parent=base, fontSize=8, leading=10, textColor=colors.HexColor("#4a5568"), alignment=1, spaceAfter=6)
cell = ParagraphStyle("cell", parent=base, fontSize=8.8, leading=11, spaceAfter=0)

def img(name, width_cm):
    w, h = PILImage.open(OUT / name).size
    return Image(str(OUT / name), width=width_cm * cm, height=width_cm * cm * h / w)

def bullets(items):
    return ListFlowable([ListItem(Paragraph(i, base), leftIndent=12) for i in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8)

def table(data, col_widths, bold_rows=()):
    t = Table(data, colWidths=[c * cm for c in col_widths])
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.8),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf2f7")]),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r in bold_rows: st.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
    t.setStyle(TableStyle(st)); return t

S = []
S += [Paragraph("House Price Prediction with Linear Regression", title),
      Paragraph("AI &amp; ML Internship – Task 1 &nbsp;|&nbsp; California Housing dataset &nbsp;|&nbsp; Prepared by: Jewel Kariya", sub)]

S += [Paragraph("1. Objective and approach", h1),
      Paragraph(f"The goal of this task was to walk through the full machine-learning workflow – data loading, exploration, preprocessing, "
                f"training, evaluation and reporting – by predicting the <b>median house value</b> of California census block groups. "
                f"The dataset has <b>{R['n_rows']:,}</b> rows and 8 numeric features (median income, house age, average rooms/bedrooms/occupancy, "
                f"population, latitude, longitude). The target is expressed in units of $100,000. Data was split 80/20 into "
                f"{R['n_train']:,} training and {R['n_test']:,} test rows (<font face='Courier'>random_state=42</font>). "
                f"A scikit-learn <i>Pipeline</i> (median imputation, standard scaling, <font face='Courier'>LinearRegression</font>) was used so that all "
                f"preprocessing is fitted on training data only.", base)]

S += [Paragraph("2. Exploratory data analysis", h1)]
miss = R["missing"]
miss_txt = ("no missing values" if not miss else "missing values in " + ", ".join(f"{k} ({v})" for k, v in miss.items()) +
            " (handled by median imputation inside the pipeline)")
tc = R["target_corr"]
S += [bullets([
        f"<b>Data quality:</b> all columns are numeric; {miss_txt}.",
        f"<b>Skewed features and outliers:</b> income, rooms, bedrooms, occupancy and population have long right tails (e.g. a block group with ~140 rooms per household).",
        f"<b>Censored target:</b> {R['n_capped']} rows ({R['n_capped']/R['n_rows']:.1%}) sit exactly at the $500,000 cap, which a linear model cannot reproduce.",
        f"<b>Correlations:</b> median income is by far the strongest predictor of price (r = {tc['MedInc']:.2f}); no other feature exceeds |r| = 0.2. "
        f"Rooms and bedrooms are strongly correlated with each other (0.85) and latitude/longitude with each other (-0.92), i.e. multicollinearity.",
        "<b>Geography:</b> expensive blocks cluster along the coast (Bay Area, Los Angeles, San Diego) – a pattern that is clearly non-linear in latitude/longitude."]),
      Spacer(1, 4), img("fig_distributions.png", 15.5),
      Paragraph("Figure 1 – Distributions of all features and the target.", cap),
      Table([[img("fig_corr.png", 7.6), img("fig_income_geo.png", 9.6)]], colWidths=[8 * cm, 9.8 * cm],
            style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
      Paragraph("Figure 2 – Correlation matrix (left); income vs. price and price by location (right).", cap)]

S += [Paragraph("3. Model and results", h1),
      Paragraph(f"A baseline Linear Regression was trained and evaluated on the held-out test set with three metrics: <b>MAE</b> (average absolute error), "
                f"<b>RMSE</b> (penalises large errors more) and <b>R<super>2</super></b> (share of price variance explained).", base)]
rows = [["Dataset", "MAE ($100k)", "RMSE ($100k)", "R2", "MAE in dollars"],
        ["Train", f"{trm['MAE']:.3f}", f"{trm['RMSE']:.3f}", f"{trm['R2']:.3f}", f"${trm['MAE']*K:,.0f}"],
        ["Test", f"{tm['MAE']:.3f}", f"{tm['RMSE']:.3f}", f"{tm['R2']:.3f}", f"${tm['MAE']*K:,.0f}"]]
S += [table(rows, [3, 3.2, 3.4, 2.4, 3.6], bold_rows=(2,)), Spacer(1, 5),
      Paragraph(f"On average the model is off by about <b>${tm['MAE']*K:,.0f}</b> and explains about <b>{tm['R2']:.0%}</b> of the variation in prices. "
                f"Train and test scores are nearly identical and 5-fold cross-validated R<super>2</super> is {R['cv_r2_mean']:.3f} ± {R['cv_r2_std']:.3f}, "
                f"so the model is <b>not overfitting – it is underfitting</b>: it is too simple for this problem.", base),
      img("fig_pred_resid.png", 16.5),
      Paragraph("Figure 3 – Predicted vs. actual (left) and residuals vs. predicted (right).", cap),
      Paragraph("<b>What the plots show.</b> Predictions follow the diagonal only loosely. The vertical stripe at $500k (the price cap) and the diagonal edge in the "
                f"residual plot are artefacts of the censored target. The residuals are not a random cloud, so the linearity and constant-variance assumptions do not "
                f"fully hold. {R['neg_pred_share']:.1%} of predictions are negative (impossible prices), and a few outlier rows produce very large errors.", base)]

top = sorted(R["coefficients"].items(), key=lambda kv: -abs(kv[1]))
S += [KeepTogether([Paragraph("4. Interpreting the model", h1),
      Table([[img("fig_coef.png", 9.2), Paragraph(
          f"The standardised coefficients show the change in predicted price per one standard deviation of each feature. "
          f"<b>MedInc</b> has the largest positive effect ({R['coefficients']['MedInc']:+.2f}): richer neighbourhoods have more expensive homes. "
          f"<b>Latitude</b> ({R['coefficients']['Latitude']:+.2f}) and <b>Longitude</b> ({R['coefficients']['Longitude']:+.2f}) are strongly negative – together they "
          f"form a crude 'further north/east is cheaper' rule. <b>AveRooms</b> ({R['coefficients']['AveRooms']:+.2f}) and <b>AveBedrms</b> "
          f"({R['coefficients']['AveBedrms']:+.2f}) have opposite signs, a typical sign of correlated features, so they should not be read individually.", base)]],
            colWidths=[9.6 * cm, 8 * cm], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])])]

S += [Paragraph("5. Improvement experiments", h1),
      Paragraph("To check which improvements actually help, several alternatives were evaluated on the same split:", base)]
crow = [["Model", "MAE", "RMSE", "R2"]] + [[c["Model"], f"{c['MAE']:.3f}", f"{c['RMSE']:.3f}", f"{c['R2']:.3f}"] for c in comp]
best = max(range(len(comp)), key=lambda i: comp[i]["R2"]) + 1
S += [table(crow, [6.8, 3, 3, 3], bold_rows=(best,)), Spacer(1, 5),
      bullets([
          "<b>Ridge</b> performs the same as plain Linear Regression – regularisation does not help when the problem is underfitting, not overfitting.",
          "<b>log(target)</b> made the model <i>worse</i>: extreme feature values are amplified by the exponential back-transform (one prediction above $3M). It would need outlier handling first.",
          "<b>Random Forest and Gradient Boosting</b> are far better because they learn non-linear effects and geography on their own."]),
      Spacer(1, 3),
      Paragraph("<b>Next steps (ideas)</b>", base),
      bullets(["Clip or remove outliers (rooms, occupancy) and treat the $500k cap explicitly.",
               "Engineer features: rooms per person, bedroom ratio, distance to the coast and to major cities, log-transforms of skewed variables.",
               "Add the <i>ocean_proximity</i> category (Kaggle CSV) with one-hot encoding.",
               "Tune non-linear models with cross-validated search (GridSearchCV / RandomizedSearchCV)."])]

S += [Paragraph("6. Conclusion", h1),
      Paragraph(f"A simple Linear Regression is a valuable, interpretable baseline (R<super>2</super> = {tm['R2']:.2f}, MAE ~ ${tm['MAE']*K/1000:.0f}k) and identifies income and location as the main "
                f"price drivers. Its limits are clear from the residual analysis, and a gradient-boosting model improves R<super>2</super> to {max(c['R2'] for c in comp):.2f}. "
                f"The trained baseline is saved as <font face='Courier'>model.pkl</font> and can be used for new predictions with <font face='Courier'>predict_app.py</font>. "
                f"<i>Data source for this run: {R['data_source']}.</i>", base)]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(1.8 * cm, 1.1 * cm, "AI & ML Internship – Task 1: Linear Regression (California Housing)")
    c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {d.page}"); c.restoreState()

doc = SimpleDocTemplate("Task1_Report.pdf", pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.8 * cm,
                        title="Task 1 – House Price Prediction with Linear Regression")
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print("Report written: Task1_Report.pdf")
