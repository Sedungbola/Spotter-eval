"""Train on all labelled data, write validation_predictions.csv and fill the December file."""
import numpy as np
import pandas as pd

from freight_model import COORDS, FreightRateModel, clean, data_path, load

train, valid = load(data_path("train_test.csv")), load(data_path("validation.csv"))
model = FreightRateModel().fit(clean(train), train["posted_rate"])
print(f"Dropped {(~model.keep).sum()} corrupted labels of {len(train):,}")

valid_clean = clean(valid)
rates = pd.Series(model.predict(valid_clean).round(2), index=valid["load_id"])
out = pd.read_csv(data_path("validation_predictions_template.csv"))
out["predicted_rate"] = out["load_id"].map(rates)
assert out["predicted_rate"].notna().all()
out.to_csv("validation_predictions.csv", index=False)

# The December file has no coordinates or market_index. Coordinates are fixed per
# city; market_index is that day's median across the loads in validation.csv.
december_file = data_path("december_chart_inputs.csv")
december = pd.read_csv(december_file)
d = december.assign(date=pd.to_datetime(december["date"]))
for side in ("pickup", "delivery"):
    where = train.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first()
    d = d.join(where, on=side)
d["market_index"] = d["date"].map(valid.groupby("date")["market_index"].median())
assert d[COORDS + ["market_index"]].notna().all().all()
december["predicted_rate"] = np.round(model.predict(clean(d)), 2)
december.to_csv(december_file, index=False)
print(december[["date", "predicted_rate"]].to_string(index=False))
