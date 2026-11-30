import json
from pathlib import Path
from PIL import Image as PI
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit, ImageReader

OUT = Path("outputs"); R = json.load(open(OUT / "results.json"))
tm, trm, comp = R["test_metrics"], R["train_metrics"], R["comparison"]
W, H = 960, 540
NAVY, BLUE, GREY, LIGHT = colors.HexColor("#1a365d"), colors.HexColor("#2b6cb0"), colors.HexColor("#4a5568"), colors.HexColor("#edf2f7")
c = canvas.Canvas("Task1_Slides.pdf", pagesize=(W, H)); c.setTitle("Task 1 - House Price Prediction (Linear Regression)")
n = [0]

def slide(title):
    if n[0]: c.showPage()
    n[0] += 1
    c.setFillColor(colors.white); c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(NAVY); c.rect(0, H - 84, W, 84, fill=1, stroke=0)
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold", 30); c.drawString(48, H - 55, title)
    c.setFillColor(GREY); c.setFont("Helvetica", 10); c.drawString(48, 20, "AI & ML Internship - Task 1 | Linear Regression on California Housing")
    c.drawRightString(W - 48, 20, str(n[0]))

def bullets(items, x, y, w, size=18, gap=12):
    c.setFont("Helvetica", size)
    for it in items:
        lines = simpleSplit(it, "Helvetica", size, w - 20)
        c.setFillColor(BLUE); c.drawString(x, y, "\u2022"); c.setFillColor(colors.HexColor("#1a202c"))
        for ln in lines:
            c.drawString(x + 20, y, ln); y -= size * 1.3
        y -= gap
    return y

def pic(name, x, y, maxw, maxh):
    w, h = PI.open(OUT / name).size; s = min(maxw / w, maxh / h)
    c.drawImage(str(OUT / name), x + (maxw - w * s) / 2, y + (maxh - h * s) / 2, w * s, h * s)

def card(x, y, w, h, big, small):
    c.setFillColor(LIGHT); c.roundRect(x, y, w, h, 10, fill=1, stroke=0)
    c.setFillColor(BLUE); c.setFont("Helvetica-Bold", 38); c.drawCentredString(x + w / 2, y + h - 52, big)
    c.setFillColor(GREY); c.setFont("Helvetica", 13)
    for i, ln in enumerate(simpleSplit(small, "Helvetica", 13, w - 16)): c.drawCentredString(x + w / 2, y + h - 78 - i * 16, ln)

# 1 title
slide("House Price Prediction with Linear Regression")
c.setFillColor(colors.HexColor("#1a202c")); c.setFont("Helvetica", 24); c.drawString(48, 360, "Build & Evaluate a Linear Regression Model")
c.setFillColor(GREY); c.setFont("Helvetica", 18)
for i, t in enumerate(["California Housing dataset (1990 US Census)", "AI & ML Internship - Task 1", "Prepared by: Jewel Kariya"]): c.drawString(48, 315 - i * 30, t)

# 2 workflow
slide("Dataset and workflow")
bullets([f"{R['n_rows']:,} California census block groups, 8 numeric features (income, house age, rooms, bedrooms, occupancy, population, latitude, longitude)",
         "Target: median house value (in $100,000)",
         f"Split 80/20 with random_state=42: {R['n_train']:,} train, {R['n_test']:,} test",
         "Pipeline: median imputation, standard scaling, LinearRegression (fitted on train data only)",
         "Metrics: MAE, RMSE, R-squared, plus 5-fold cross-validation"], 48, 420, 860)

# 3 EDA
slide("Key findings from EDA")
tc = R["target_corr"]
bullets([f"Median income is the strongest predictor (r = {tc['MedInc']:.2f}); all other features have |r| < 0.2",
         f"{R['n_capped']} rows ({R['n_capped']/R['n_rows']:.1%}) are capped at $500k (censored target)",
         "Long-tailed features and outliers (e.g. ~140 rooms per household)",
         "Correlated features: rooms/bedrooms (0.85), latitude/longitude (-0.92)",
         "Coastal areas are far more expensive - a non-linear geographic pattern"], 48, 420, 400, size=16, gap=10)
pic("fig_income_geo.png", 470, 110, 450, 330)

# 4 metrics
slide("Model performance (test set)")
card(48, 290, 270, 140, f"{tm['MAE']:.3f}", f"MAE (about ${tm['MAE']*1e5:,.0f} average error)")
card(345, 290, 270, 140, f"{tm['RMSE']:.3f}", f"RMSE (about ${tm['RMSE']*1e5:,.0f})")
card(642, 290, 270, 140, f"{tm['R2']:.3f}", "R-squared (share of variance explained)")
bullets([f"Train R-squared {trm['R2']:.3f} vs test {tm['R2']:.3f}; CV R-squared {R['cv_r2_mean']:.3f} +/- {R['cv_r2_std']:.3f}",
         "Close train/test scores: the model is underfitting, not overfitting",
         "Income and location are the main drivers (largest coefficients)"], 48, 240, 860, size=17)

# 5 plots
slide("Predicted vs. actual and residuals")
pic("fig_pred_resid.png", 48, 150, 864, 300)
bullets(["Predictions follow the diagonal loosely; the $500k cap creates a vertical stripe and a diagonal edge in the residuals",
         f"Residuals show a pattern (assumptions violated); {R['neg_pred_share']:.1%} of predictions are negative"], 48, 130, 864, size=15, gap=6)

# 6 comparison
slide("Can we do better?")
pic("fig_comparison.png", 48, 215, 864, 235)
bullets(["Ridge: no gain. log(target): worse (outliers amplified by exp)",
         f"Random Forest R-squared {comp[3]['R2']:.2f} and Gradient Boosting {comp[4]['R2']:.2f} vs baseline {comp[0]['R2']:.2f}"], 48, 190, 864, size=16, gap=6)

#7 improvements
slide("Improvement ideas and conclusion")
bullets(["Remove or clip outliers and handle the $500k cap explicitly",
         "Engineer features: rooms per person, distance to coast / major cities, log-transforms",
         "Add the ocean_proximity category (one-hot encoded)",
         "Use non-linear models and tune them with cross-validated search",
         f"Conclusion: Linear Regression is an interpretable baseline (R-squared {tm['R2']:.2f}); gradient boosting reaches {max(x['R2'] for x in comp):.2f}"], 48, 420, 860)
c.save(); print("Slides written: Task1_Slides.pdf")
