"""Train Random Forest flood models on artifacts/daily_features.parquet.
Usage: python train_model.py
(Only run prepare_data.py first if you want to rebuild the cleaned data from the raw CSV.)"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, mean_absolute_error, r2_score, confusion_matrix)
from flood_core import FEATURES, HORIZONS, new_classifier, new_regressor

ART = "artifacts"
TRAIN_END, TEST_START = "2023-12-31", "2025-01-01"   # train <= 2023 | validation = 2024 | test >= 2025


def best_threshold(y, p):
    """Alert threshold that gives the best F1 on the validation year."""
    grid = np.arange(0.1, 0.8, 0.02)
    return float(grid[np.argmax([f1_score(y, p >= t) for t in grid])])


def evaluate(y, p, thr, gap):
    """Classification metrics + the naive 'tomorrow = today' baseline."""
    y = np.asarray(y).astype(int)
    pred = (p >= thr).astype(int)
    persist = (np.asarray(gap) > 0).astype(int)
    onset = np.asarray(gap) <= 0                      # hardest case: not flooding yet today
    return dict(
        n_test=int(len(y)), test_flood_rate=float(y.mean()), threshold=thr,
        accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
        precision=precision_score(y, pred), recall=recall_score(y, pred), f1=f1_score(y, pred),
        roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
        baseline_accuracy=accuracy_score(y, persist), baseline_f1=f1_score(y, persist),
        onset_n_pos=int(y[onset].sum()),
        onset_recall=float(recall_score(y[onset], pred[onset])) if y[onset].sum() else None,
        onset_precision=float(precision_score(y[onset], pred[onset])) if pred[onset].sum() else None,
        confusion=confusion_matrix(y, pred).tolist())


def train_all(data):
    """Train + evaluate one Random Forest per target, then refit on all data for deployment."""
    train = data[data.date <= TRAIN_END]
    valid = data[(data.date > TRAIN_END) & (data.date < TEST_START)]
    test = data[data.date >= TEST_START]
    print(f"rows  train/val/test: {len(train)} / {len(valid)} / {len(test)}")

    metrics, models, importance, test_preds = {}, {}, {}, []
    # targets: flood on day +1/+2/+3 (with a level regressor) and 'any flood in next 7 days'
    for key in [*HORIZONS, "w7"]:
        target = f"y{key}" if key != "w7" else "w7"
        tr, va, te = (d.dropna(subset=[target]) for d in (train, valid, test))

        clf = new_classifier().fit(tr[FEATURES], tr[target])
        thr = best_threshold(va[target], clf.predict_proba(va[FEATURES])[:, 1])
        p_test = clf.predict_proba(te[FEATURES])[:, 1]
        m = evaluate(te[target], p_test, thr, te["gap"])
        m["horizon_days"] = 7 if key == "w7" else key

        full = data.dropna(subset=[target])
        models[key] = dict(clf=new_classifier().fit(full[FEATURES], full[target]), threshold=thr)

        if key != "w7":      # level regression: predict the CHANGE in level vs. flood stage
            gcol = f"g{key}"
            tr_r, te_r, full_r = (d.dropna(subset=[gcol]) for d in (train, test, data))
            reg = new_regressor().fit(tr_r[FEATURES], tr_r[gcol] - tr_r["gap"])
            pred_level = te_r["gap"] + reg.predict(te_r[FEATURES])
            m.update(reg_mae_m=mean_absolute_error(te_r[gcol], pred_level), reg_r2=r2_score(te_r[gcol], pred_level),
                     reg_baseline_mae_m=mean_absolute_error(te_r[gcol], te_r["gap"]))
            models[key]["reg"] = new_regressor().fit(full_r[FEATURES], full_r[gcol] - full_r["gap"])

        metrics[str(key)] = m
        importance[str(key)] = pd.Series(clf.feature_importances_, index=FEATURES)
        test_preds.append(te[["date", "segment", "station"]].assign(y=te[target], p=p_test, h=m["horizon_days"]))
        print(f"+{key}: acc={m['accuracy']:.3f}  F1={m['f1']:.3f}  recall={m['recall']:.3f}  AUC={m['roc_auc']:.3f}"
              + (f"  level MAE={m['reg_mae_m']:.3f} m" if key != "w7" else ""))
    return metrics, models, importance, test_preds


if __name__ == "__main__":
    data = pd.read_parquet(f"{ART}/daily_features.parquet")
    data["date"] = pd.to_datetime(data["date"])
    metrics, models, importance, test_preds = train_all(data)

    joblib.dump(dict(models=models, medians=data[FEATURES].median()), f"{ART}/flood_models.joblib", compress=3)
    pd.DataFrame(importance).to_csv(f"{ART}/feature_importance.csv")
    pd.concat(test_preds).to_parquet(f"{ART}/test_predictions.parquet", index=False)
    json.dump(dict(metrics=metrics, train_end=TRAIN_END, test_start=TEST_START, rows=len(data),
                   stations=int(data.station.nunique()), segments=int(data.segment.nunique()),
                   date_min=str(data.date.min().date()), date_max=str(data.date.max().date())),
              open(f"{ART}/metrics.json", "w"), indent=2, default=float)
    print("saved models + metrics to", ART)
