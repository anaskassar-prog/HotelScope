"""Select a decision threshold from grouped out-of-fold training predictions."""
from pathlib import Path
import base64
import hashlib
import html
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_Preprocessing"))
sys.path.insert(0, str(ROOT / "06_Model_Tuning"))
from preprocessing import read_split
import tune_models


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def evaluate_threshold(y, probability, threshold):
    predicted = probability > threshold
    positive = y == 1
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & ~positive))
    fn = int(np.sum(~predicted & positive))
    tn = int(np.sum(~predicted & ~positive))
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(y),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "alerts": tp + fp,
    }


def predict_bookings(data, policy):
    """Predict raw bookings with the saved decision threshold."""
    with threadpool_limits(limits=2):
        probabilities = policy["pipeline"].predict_proba(data)[:, 1]
    return pd.DataFrame({
        "cancellation_probability": probabilities,
        "prediction": (probabilities > policy["threshold"]).astype(np.int8),
    }, index=data.index)


def write_artifacts(output, curve, comparison, summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    selected = summary["selected_threshold"]
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for metric, color in [("precision", "#1e415d"), ("recall", "#c87524"), ("f1", "#008489")]:
        ax.plot(curve.threshold, curve[metric], color=color, label=metric)
    ax.axvline(0.5, color="#777777", linestyle="--", label="Başlangıç eşiği 0,50")
    ax.axvline(selected, color="#008489", linestyle=":", label=f"Seçilen eşik {selected:.2f}")
    ax.set(xlabel="Karar eşiği", ylabel="Skor", xlim=(0, 1), ylim=(0, 1.04),
           title="Eğitim OOF tahminlerinde karar eşiği")
    ax.legend(loc="lower left", ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "oof_threshold_curve.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, row in zip(axes, comparison.itertuples()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=summary["validation_rows"])
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, f"{count:,}", ha="center", va="center", fontsize=15,
                    color="white" if count > summary["validation_rows"] * 0.5 else "#18364a")
        ax.set_xticks([0, 1], ["İptal değil", "İptal"])
        ax.set_yticks([0, 1], ["İptal değil", "İptal"])
        ax.set(xlabel="Tahmin", ylabel="Gerçek", title=f"Eşik {row.threshold:.2f}")
    fig.suptitle("Sabit doğrulama kümesi — eşik karşılaştırması")
    fig.savefig(output / "threshold_confusion_matrices.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    measures = ["accuracy", "precision", "recall", "f1"]
    for i, row in enumerate(comparison.itertuples()):
        bars = ax.bar(np.arange(4) + (i - 0.5) * 0.34,
                      [getattr(row, name) for name in measures], 0.33,
                      color=["#8995a2", "#008489"][i], label=f"Eşik {row.threshold:.2f}")
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(np.arange(4), measures)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Skor")
    ax.set_title("Doğrulama metrikleri")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "threshold_metrics.png", dpi=160)
    plt.close(fig)

    score_table = comparison[["policy", "threshold", "accuracy", "precision", "recall", "f1"]].to_html(
        index=False, float_format=lambda value: f"{value:.4f}", border=0,
    )
    count_table = comparison[["policy", "tp", "fn", "fp", "tn", "alerts"]].to_html(index=False, border=0)
    images = ""
    for name in ["oof_threshold_curve.png", "threshold_metrics.png", "threshold_confusion_matrices.png"]:
        encoded = base64.b64encode((output / name).read_bytes()).decode("ascii")
        images += f'<img alt="{name}" src="data:image/png;base64,{encoded}">'
    delta = summary["validation_changes"]
    page = """<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aşama 7 — Karar eşiği</title><style>body{font:16px/1.65 "Segoe UI",Arial,sans-serif;color:#203345;background:#f4f6f8;margin:0}
main{max-width:1100px;margin:auto;padding:30px}section{background:white;padding:26px;margin:20px 0;border-radius:12px}
h1{font-size:30px}h2{font-size:23px}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #dce3e8;text-align:right}
td:first-child,th:first-child{text-align:left}img{width:100%;height:auto;margin:15px 0}code{overflow-wrap:anywhere}</style>
<main><section><p>Hotel Booking Demand · Aşama 7</p><h1>Karar eşiği analizi</h1>"""
    page += f'<p>Model <strong>{html.escape(summary["model_name"])}</strong>. Eğitim OOF F1 ölçütüyle seçilen eşik <strong>{selected:.2f}</strong>.</p>'
    page += """<p>Her eğitim satırının olasılığı, o satırı ve onunla tamamen aynı kayıt grubunu eğitimde görmeyen bir modelden alındı.
Önceki aşamanın aynı üç gruplu katı kullanıldı. Her katta ön işleme yeniden öğrenildi. Böylece 83.573 satırın her biri için bir OOF tahmini üretildi.</p>
<p>0 ile 1 arasında 0,01 adımlı 101 eşik karşılaştırıldı. En yüksek OOF F1 seçildi; eşitlikte 0,50'ye yakın olan, yine eşitse daha yüksek olan eşik kullanılır.
Karar kuralı olasılık &gt; eşiktir. Eşik seçimi sabit doğrulama verisi okunmadan kaydedildi.</p></section><section><h2>Doğrulama sonuçları</h2>"""
    page += score_table + count_table
    page += f'<p>Seçilen eşikle doğru yakalanan iptal sayısı değişimi {delta["tp"]:+d}, yanlış alarm değişimi {delta["fp"]:+d}, gözden kaçan iptal değişimi {delta["fn"]:+d}.</p>'
    page += images + """</section><section><h2>Yorumlama</h2><p>Karar eşiği düşürülünce daha çok rezervasyon iptal olarak işaretlenebilir;
bu durum yakalanan iptalleri ve yanlış alarmları birlikte artırabilir. Bu deney F1 hedefini kullanır.
Yanlış alarm ve kaçırılan iptal için parasal maliyet varsayılmadı.</p>
<p>İki doğrulama karşılaştırması aynı model olasılıklarını kullanır; ROC-AUC, Average Precision ve Brier skoru eşik değişiminden etkilenmez.
Eşik seçimi olasılık kalibrasyonu değildir.</p>
<p>Model ve hiperparametreleri daha önce aynı eğitim verisindeki CV ile seçildi. Bu nedenle OOF sonuçları iç içe CV'den gelen tamamen tarafsız bir genelleme tahmini değildir.
Sabit doğrulama ayrı bir kontrol sağlar ve önceki geliştirme aşamalarında da kullanılmıştır. Sonraki nihai değerlendirme ayrılmış test kümesinde yapılacaktır.</p>
<h2>Kaydedilen karar kuralı</h2><p><code>decision_policy.joblib</code> model ve seçilen eşiği birlikte içerir.
<code>predict_bookings(data, policy)</code> bu eşiği uygulayan giriş noktasıdır; pipeline'ın varsayılan predict metodunun eşiği ayrı kalır.
Notebook içinde yeniden yükleme ve eşitlik sınırı kontrolleri gösterilir.</p>
<p><code>Run_Threshold_Analysis.ps1</code> üç OOF eğitimini ve raporları yeniden üretir.
<code>07_Karar_Esigi.ipynb</code> sonuçları açıklar.
Kullanım sırasında 04_Preprocessing, 06_Model_Tuning ve 07_Threshold_Analysis klasörleri Python modül yoluna eklenir.</p></section></main></html>"""
    (output / "07_Karar_Esigi_Raporu.html").write_text(page, encoding="utf-8")


def run(project_root=None):
    root = Path(project_root) if project_root else ROOT
    output = root / "07_Threshold_Analysis"
    output.mkdir(exist_ok=True)
    tuning = json.loads((root / "06_Model_Tuning/tuning_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "data/splits/split_metadata.json").read_text(encoding="utf-8-sig"))
    selected_id = tuning["selected_by_cv"]
    model_path = root / "06_Model_Tuning" / f"{selected_id}_tuned_pipeline.joblib"
    model = joblib.load(model_path)
    train = read_split(root, "train", metadata)
    assert tuning["split_hashes"]["train"] == next(r["sha256"] for r in metadata["splits"] if r["split"] == "train")
    X = train.drop(columns="is_canceled")
    y = train["is_canceled"].to_numpy()
    folds = pd.read_csv(root / "06_Model_Tuning/cv_fold_assignments.csv", dtype={"group_id": "uint64"})
    manifest = pd.read_csv(root / "data/splits/split_manifest.csv")
    train_source = manifest.loc[manifest["split"].eq("train"), "source_row"].to_numpy()
    np.testing.assert_array_equal(folds["source_row"].to_numpy(), train_source)
    groups = pd.util.hash_pandas_object(train, index=False).to_numpy(dtype=np.uint64)
    np.testing.assert_array_equal(folds["group_id"].to_numpy(), groups)
    assert set(folds["holdout_fold"]) == {0, 1, 2}
    assert folds.groupby("group_id")["holdout_fold"].nunique().max() == 1

    oof = np.full(len(train), np.nan)
    coverage = np.zeros(len(train), dtype=int)
    for fold in range(3):
        holdout = folds["holdout_fold"].eq(fold).to_numpy()
        fit = ~holdout
        assert not np.intersect1d(groups[fit], groups[holdout]).size
        estimator = clone(model)
        print(f"OOF fold {fold + 1}/3", flush=True)
        with threadpool_limits(limits=2):
            estimator.fit(X.loc[fit], y[fit])
            oof[holdout] = estimator.predict_proba(X.loc[holdout])[:, 1]
        coverage[holdout] += 1
    assert np.all(coverage == 1) and np.isfinite(oof).all()
    assert ((oof >= 0) & (oof <= 1)).all()
    pd.DataFrame({
        "source_row": train_source, "holdout_fold": folds["holdout_fold"],
        "is_canceled": y, "oof_probability": oof,
    }).to_csv(output / "training_oof_predictions.csv", index=False, encoding="utf-8-sig")
    curve = pd.DataFrame([evaluate_threshold(y, oof, t) for t in np.linspace(0, 1, 101)])
    curve.to_csv(output / "oof_threshold_metrics.csv", index=False, encoding="utf-8-sig")
    tied = curve.loc[np.isclose(curve.f1, curve.f1.max(), rtol=0, atol=1e-12)].copy()
    tied["distance_from_half"] = (tied.threshold - 0.5).abs()
    chosen = tied.sort_values(["distance_from_half", "threshold"], ascending=[True, False]).iloc[0]
    threshold = float(chosen.threshold)
    selection = {
        "model_id": selected_id, "selected_threshold": threshold,
        "criterion": "maximum pooled training OOF F1 on grid 0..1 step 0.01",
        "oof_selected_f1": float(chosen.f1), "comparison": "strict greater-than",
        "source_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (output / "threshold_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    validation = read_split(root, "validation", metadata)
    assert tuning["split_hashes"]["validation"] == next(r["sha256"] for r in metadata["splits"] if r["split"] == "validation")
    X_validation = validation.drop(columns="is_canceled")
    y_validation = validation["is_canceled"].to_numpy()
    policy = {"pipeline": model, "threshold": threshold, "model_id": selected_id,
              "positive_label": 1, "decision_rule": "probability > threshold"}
    forecast = predict_bookings(X_validation, policy)
    probability = forecast["cancellation_probability"].to_numpy()
    cached = pd.read_csv(root / "06_Model_Tuning/validation_predictions.csv")
    validation_source = manifest.loc[manifest["split"].eq("validation"), "source_row"].to_numpy()
    np.testing.assert_array_equal(cached.source_row, validation_source)
    np.testing.assert_allclose(probability, cached[selected_id + "_probability"], rtol=1e-12, atol=1e-12)
    baseline = evaluate_threshold(y_validation, probability, 0.5)
    selected = evaluate_threshold(y_validation, probability, threshold)
    np.testing.assert_allclose(selected["f1"], f1_score(y_validation, forecast.prediction), rtol=0, atol=1e-12)
    comparison = pd.DataFrame([
        {"policy": "Başlangıç", **baseline}, {"policy": "OOF ile seçilen", **selected},
    ])
    comparison.to_csv(output / "validation_threshold_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "source_row": validation_source, "is_canceled": y_validation, "probability": probability,
        "prediction_at_0_5": (probability > 0.5).astype(int), "prediction_selected": forecast.prediction,
    }).to_csv(output / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    joblib.dump(policy, output / "decision_policy.joblib", compress=3)
    restored = joblib.load(output / "decision_policy.joblib")
    restored_forecast = predict_bookings(X_validation.head(25), restored)
    np.testing.assert_allclose(restored_forecast.cancellation_probability, probability[:25], rtol=0, atol=0)
    np.testing.assert_array_equal(restored_forecast.prediction, forecast.prediction.head(25))
    # Strict comparison excludes an exact threshold tie.
    boundary = np.array([np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf)])
    np.testing.assert_array_equal(boundary > threshold, [False, False, True])
    summary = {
        **selection, "model_name": tune_models.LABELS[selected_id],
        "train_rows": len(train), "validation_rows": len(validation), "oof_fits": 3,
        "threshold_candidates": len(curve), "group_overlap": 0,
        "oof_baseline": evaluate_threshold(y, oof, 0.5),
        "oof_selected": evaluate_threshold(y, oof, threshold),
        "validation_comparison": comparison.to_dict(orient="records"),
        "validation_changes": {key: selected[key] - baseline[key] for key in ["tp", "fp", "fn", "tn", "alerts", "f1"]},
        "probability_metrics": {"roc_auc": roc_auc_score(y_validation, probability),
                                "average_precision": average_precision_score(y_validation, probability),
                                "brier_score": brier_score_loss(y_validation, probability)},
        "checks": {"exact_oof_coverage": True, "group_disjointness": True,
                   "cached_probabilities_match": True, "policy_reload_match": True, "threshold_boundary": True},
    }
    (output / "threshold_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_artifacts(output, curve, comparison, summary)
    print("COMPLETE " + json.dumps(summary, ensure_ascii=True), flush=True)
    return summary


if __name__ == "__main__":
    run()
