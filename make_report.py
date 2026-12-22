"""Build report.docx from the saved results and the scorer's chart."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt

from freight_model import AdditiveModel, clean, data_path, load

raw, valid = load(data_path("train_test.csv")), load(data_path("validation.csv"))
train, val = clean(raw), clean(valid)
base = AdditiveModel().fit(train, raw["posted_rate"])
frames = pd.concat([train, val])
frames["rpm"] = base.predict_log(frames) - np.log(frames["distance"])
corr = frames.groupby(frames["date"].dt.month)[["quote_signal", "rpm"]].apply(
    lambda g: g["quote_signal"].corr(g["rpm"]))
fig, ax = plt.subplots(figsize=(7.4, 2.8), dpi=180)
names = pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b")
ax.axvspan(9.5, 11.5, color="#EEF1F2", zorder=0)
ax.text(10.5, 1.12, "Months to predict", ha="center", fontsize=9, color="#1F2A2E", fontweight="bold")
ax.bar(names, corr, width=0.7, color="#064A56", zorder=2)
for i, value in enumerate(corr):
    if abs(value) < 0.1:  # too small to see as a bar
        ax.text(i, 0.08, f"{value:.2f}".replace("-0.00", "0.00"), ha="center", va="bottom", fontsize=9, color="#1F2A2E", fontweight="bold")
ax.axhline(0, color="#455A60", lw=0.8, zorder=1)
ax.set_ylim(-1.15, 1.3)
ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_ylabel("Correlation", color="#455A60")
ax.grid(axis="y", color="#E3E8EA", lw=0.8, zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0, colors="#455A60")
fig.tight_layout()
fig.savefig("results/quote_signal.png")

bt = pd.read_csv("results/backtest.csv")
label = {**{f"future-{n}": f"Train Jan-{names[n-1]}, test {names[n]}-{names[n+1]}" for n in range(4, 9)},
         "random": "Random 80/20 (reference only)",
         **{f"cities-{i}": f"8 unseen cities, Sep-Oct (group {i+1})" for i in range(3)}}


def table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header), style="Light Grid Accent 1")
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = text
    for row in rows:
        for cell, text in zip(t.add_row().cells, row):
            cell.text = str(text)
    if len(header) > 3:
        t.autofit = False
        for row in t.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for i, cell in enumerate(row.cells):
                cell.width = Inches(2.1 if i == 0 else 0.72)
        for i, col in enumerate(t.columns):
            col.width = Inches(2.1 if i == 0 else 0.72)
    doc.add_paragraph()


doc = Document()
doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", Pt(10.5)
last = bt[(bt.fold == "future-8")].set_index("model").loc["final"]
doc.add_heading("Freight rate prediction: validation report", 0)
doc.add_paragraph("Samuel Edungbola")
doc.add_paragraph(
    f"The final model predicts Sep-Oct loads, after training only on Jan-Aug, with a mean absolute error of "
    f"${last.mae_clean:.0f} ({last.mape_clean:.1f}%) on loads with valid labels. Including the roughly 1.4% of loads whose "
    f"posted rate looks corrupted, the error is ${last.mae_all:.0f} ({last.mape_all:.1f}%).")
doc.add_heading("How the data was split", 1)
doc.add_paragraph(
    "The labelled loads cover Jan-Oct 2025 and the loads to predict cover Nov-Dec 2025. The test therefore has to be "
    "a forecast, so I trained on the earlier months and tested on the next two, repeated from five starting points. "
    "A random split mixes the same days into both sides and hides errors in the overall price level.")
doc.add_paragraph(
    "About 12% of the loads to predict touch one of eight cities that never appear in training. I tested that case "
    "separately by removing eight cities from training entirely, then predicting only their Sep-Oct loads.")
doc.add_heading("Results", 1)
rows = []
for f in label:
    g = bt[bt.fold == f].set_index("model")
    rows.append([label[f], f"${g.mae_clean['final']:.0f}", f"{g.mape_clean['final']:.2f}%", f"${g.mae_all['final']:.0f}",
                 f"${g.rmse_all['final']:.0f}", f"{g.mape_clean['additive_only']:.2f}%", f"{g.mape_clean['no_time_trend']:.2f}%"])
table(doc, ["Split", "MAE, valid labels", "MAPE, valid labels", "MAE, all", "RMSE, all", "MAPE without trees", "MAPE without time trend"], rows)
doc.add_paragraph(
    "Error on all rows is dominated by the corrupted labels, which cannot be predicted from the inputs. "
    "The time trend and yearly cycle hurt with only four months of history but help in every later split, and the final "
    "model trains on ten months. I chose features using these same splits, so the scores may be slightly optimistic. "
    "Ten months cannot fully confirm a yearly cycle; removing the cycle would lower Nov-Dec predictions by under 1%.")
doc.add_heading("Data issues and treatment", 1)
table(doc, ["Issue", "Evidence", "Treatment"], [
    ["quote_signal is unstable", "Tracks rate per mile almost perfectly, but the direction flips between months; no relationship in Aug, Nov or Dec", "Excluded"],
    ["Corrupted rates", f"{(~base.keep).sum()} loads priced at under half or over twice the expected rate, with a clear gap to the rest", "Excluded from training"],
    ["Negative weights", f"{(raw.weight < 0).sum()} training and {(valid.weight < 0).sum()} prediction loads; rates fit the positive value", "Sign removed"],
    ["Missing weight", f"{raw.weight.isna().sum()} training, {valid.weight.isna().sum()} prediction", "Typical weight (31,300 lb)"],
    ["Missing market_index", f"{raw.market_index.isna().sum()} training, {valid.market_index.isna().sum()} prediction", "Same-day median"],
    ["Distances of exactly 70 miles", f"{(raw.distance == 70).sum()} training, {(valid.distance == 70).sum()} prediction loads, some on lanes that are far longer in reality; their rates fit 70 miles", "Kept as given"],
    ["Coordinates are not true city locations", "For example, Boston is placed at longitude -69.5 and Phoenix at latitude 28.8", "Used only as a smooth regional map, held flat south of the training cities (affects Laredo)"],
    ["Unseen cities", "8 cities, 12% of prediction loads", "Location used instead of city name"],
])
doc.add_heading("Why quote_signal was excluded", 2)
doc.add_paragraph(
    "The chart shows, for each month, how closely quote_signal follows the expected rate per mile (1 or -1 is a perfect "
    "match, 0 is no relationship). It matches almost perfectly in most months, but the direction flips, and in August, "
    "November and December there is no relationship at all.").paragraph_format.keep_with_next = True
doc.add_picture("results/quote_signal.png", width=Inches(6.0))
doc.add_paragraph(
    "Expected rate per mile comes from the model, because Nov-Dec have no prices. Adding quote_signal changed "
    "backtest error only slightly, sometimes for the better, but it carries no information in the months being predicted.")
doc.add_heading("Model", 1)
doc.add_paragraph(
    "Rates behave multiplicatively, so the model predicts the logarithm of the rate in two steps. A regularised linear "
    "model covers distance, weight, equipment, region, market index, weekday, the rise in the last four weeks of each "
    "quarter, and the time trend. LightGBM then corrects what is left using load attributes only. Tree models cannot "
    "extend a trend past the training dates, so the linear part handles time.")
doc.add_heading("Comparison with standalone tree models", 1)
cmp = pd.read_csv("results/model_comparison.csv")
g = cmp[cmp.fold.str.startswith("future")].groupby("model")
city = cmp[cmp.fold.str.startswith("cities")].groupby("model").mape_clean.mean()
table(doc, ["Model", "Average error", "Variance", "Unseen cities"], [
    [m, f"{g.mape_clean.mean()[m]:.2f}%", f"{g.mape_clean.var()[m]:.3f}", f"{city[m]:.2f}%"]
    for m in ("Final model", "Final with XGBoost", "LightGBM", "XGBoost", "Random Forest")])
doc.add_picture("results/model_comparison.png", width=Inches(5.4))
doc.add_paragraph(
    "Errors are MAPE on valid labels. Average and variance are across the five future test periods; with only five, "
    "small differences in variance are not meaningful. All models used the same splits, cleaned labels and input data. "
    "The tree settings here are sensible defaults; tuning is covered below. The standalone trees mostly predict too low on future months "
    "because they cannot extend the price trend. Replacing LightGBM with XGBoost inside the final model makes "
    "almost no difference.")
doc.add_heading("Tuning the tree models", 1)
tn = pd.read_csv("results/tuning.csv")
tn["test"] = tn.fold.str.split("-").str[0]
tn = tn.pivot_table(index=["model", "settings"], columns="test", values="mape_clean", dropna=False)
fin = pd.read_csv("results/tuning.csv").query("model == 'Final model'")
fin = fin.groupby(fin.fold.str.split("-").str[0]).mape_clean.mean()
table(doc, ["Model", "Future, default", "Future, tuned", "Unseen cities, default", "Unseen cities, tuned"], [
    ["Final model (not tuned here)", f"{fin.future:.2f}%", "-", f"{fin.cities:.2f}%", "-"]] + [
    [m] + [f"{tn.loc[(m, s), c]:.2f}%" for c in ("future", "cities") for s in ("default", "tuned")]
    for m in ("LightGBM", "XGBoost", "Random Forest")])
doc.add_paragraph(
    "I tried 14 random settings plus the defaults for each model, chose the best using January-June only, and tested on "
    "three periods from July to October. The search kept LightGBM's defaults. The XGBoost and Random Forest settings that "
    "won on January-June did no better on the July-October tests. On unseen cities, tuning helped Random Forest and hurt "
    "XGBoost. The final model stayed ahead of every tuned model on both tests. "
    "This was a small search; a larger one could find slightly better settings. The final model's features were chosen "
    "using all the forward tests, which gives it a small advantage here.")
doc.add_heading("Prediction ranges", 1)
rc = pd.read_csv("results/range_check.csv").iloc[0]
doc.add_paragraph(
    f"Each prediction also has a 90% range, based on the errors in the forward tests. A range of about "
    f"±{rc.checked_width_pct:.1f}%, set using May-Aug errors only, contained {rc.coverage_all:.1f}% of Sep-Oct loads, including those "
    f"with corrupted rates, and {rc.coverage_unseen_cities:.1f}% of Sep-Oct loads touching unseen cities. The final ranges use "
    f"May-Oct errors, which gives about ±{rc.final_width_pct:.1f}%. They are in results/prediction_ranges.csv.")
doc.add_heading("December prediction", 1)
doc.add_picture("scorer_results/candidate_december.png", width=Inches(6.4))
dec = pd.read_csv(data_path("december_chart_inputs.csv")).predicted_rate
doc.add_paragraph(
    f"Predicted rates run from ${dec.min():.0f} to ${dec.max():.0f}. The weekly wave follows the market index and weekday; "
    "the rise through the month is mainly the quarter-end effect seen in March, June and September. The December file has "
    "no market index, so I used each day's median from the loads in validation.csv.")
doc.core_properties.author, doc.core_properties.comments = "Samuel Edungbola", ""
doc.core_properties.title = "Freight rate prediction: validation report"
doc.save("report.docx")
