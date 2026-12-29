"""Fit three initial classifiers and compare them on the fixed validation split."""
from pathlib import Path
import base64
import html
import json
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, log_loss, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_Preprocessing"))
from preprocessing import build_preprocessor, read_split

MODELS = {
    "dummy": ("Çoğunluk referansı", DummyClassifier(strategy="prior")),
    "logistic": ("Lojistik Regresyon", LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=42)),
    "tree": ("Karar Ağacı", DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=42)),
}
COLORS = {"dummy": "#8995a2", "logistic": "#007f87", "tree": "#c87524"}


def evaluate(y, probability):
    # Match sklearn binary argmax behavior: an exact 0.5 tie predicts class 0.
    predicted = (probability > 0.5).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(y, probability),
        "brier_score": brier_score_loss(y, probability),
        "log_loss": log_loss(y, probability, labels=[0, 1]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def draw_charts(output, metrics, y_validation, predictions):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    validation = metrics.loc[metrics["split"].eq("validation")].set_index("model_id")
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    measures = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    positions = np.arange(len(measures))
    for offset, model_id in enumerate(MODELS):
        values = validation.loc[model_id, measures].to_numpy(dtype=float)
        bars = ax.bar(positions + (offset - 1) * 0.26, values, width=0.25,
                      color=COLORS[model_id], label=MODELS[model_id][0])
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Skor")
    ax.set_title("İlk modeller — doğrulama kümesi")
    ax.legend(loc="upper left", ncols=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for ax, model_id in zip(axes, MODELS):
        row = validation.loc[model_id]
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=len(y_validation))
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=15,
                    color="white" if value > len(y_validation) * 0.5 else "#18364a")
        ax.set_xticks([0, 1], ["İptal değil (0)", "İptal (1)"])
        ax.set_yticks([0, 1], ["İptal değil (0)", "İptal (1)"])
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_title(MODELS[model_id][0])
    fig.suptitle("Hata matrisleri — doğrulama verisi")
    fig.savefig(output / "confusion_matrices.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for model_id in MODELS:
        probability = predictions[model_id]
        fpr, tpr, _ = roc_curve(y_validation, probability)
        precision, recall, _ = precision_recall_curve(y_validation, probability)
        row = validation.loc[model_id]
        axes[0].plot(fpr, tpr, color=COLORS[model_id],
                     label=f"{MODELS[model_id][0]} (AUC={row.roc_auc:.3f})")
        axes[1].step(recall, precision, where="post", color=COLORS[model_id],
                     label=f"{MODELS[model_id][0]} (AP={row.average_precision:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#999999", linewidth=1)
    axes[1].axhline(y_validation.mean(), linestyle="--", color="#999999", linewidth=1)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.legend(loc="lower left", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(xlabel="Yanlış pozitif oranı", ylabel="Recall", title="ROC eğrileri")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall eğrileri")
    fig.savefig(output / "roc_pr_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    positions = np.arange(len(MODELS))
    for shift, split, color in [(-0.17, "train", "#1e415d"), (0.17, "validation", "#008489")]:
        values = metrics.loc[metrics["split"].eq(split)].set_index("model_id").loc[list(MODELS), "f1"]
        bars = ax.bar(positions + shift, values, 0.32, label=split, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(positions, [value[0] for value in MODELS.values()])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("Eğitim ve doğrulama F1 karşılaştırması")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "train_validation_gap.png", dpi=160)
    plt.close(fig)


def write_report(output, metrics, summary):
    validation = metrics.loc[metrics["split"].eq("validation")]
    columns = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    table = validation[columns].to_html(index=False, float_format=lambda v: f"{v:.4f}", border=0)
    errors = validation[["model", "tn", "fp", "fn", "tp"]].to_html(index=False, border=0)
    figures = ""
    for file in ["model_comparison.png", "confusion_matrices.png", "roc_pr_curves.png", "train_validation_gap.png"]:
        encoded = base64.b64encode((output / file).read_bytes()).decode("ascii")
        figures += f'<img alt="{html.escape(file)}" src="data:image/png;base64,{encoded}">'
    best = summary["highest_validation_f1"]
    content = """<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aşama 5 — İlk sınıflandırma modelleri</title>
<style>body{font:16px/1.65 "Segoe UI",Arial,sans-serif;color:#203345;background:#f4f6f8;margin:0}
main{max-width:1180px;padding:32px;margin:auto}section{background:white;padding:26px;margin:22px 0;border-radius:12px}
h1{font-size:30px}h2{font-size:23px}img{width:100%;height:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:10px;text-align:right;border-bottom:1px solid #dce3e8}th:first-child,td:first-child{text-align:left}
code{overflow-wrap:anywhere}p{max-width:100ch}</style><main><section><p>Hotel Booking Demand · Aşama 5</p>
<h1>İlk sınıflandırma modelleri</h1>
<p>83.573 eğitim rezervasyonu üzerinde üç model kuruldu ve 17.922 doğrulama rezervasyonunda karşılaştırıldı.
Pozitif sınıf iptal edilen rezervasyondur. Model seçimi için ilk karşılaştırma ölçütü F1 olarak alındı.
Bu rapor sabit doğrulama ayrımındaki ilk sonuçları gösterir.</p>"""
    content += table
    content += f'<p>Bu üç başlangıç modeli içinde en yüksek doğrulama F1 değeri <strong>{html.escape(best["model"])}</strong> modelinde: <strong>{best["f1"]:.4f}</strong>. Nihai model seçimi sonraki deneylerle yapılacaktır.</p></section>'
    content += """<section><h2>Modeller ve deney ayarları</h2><ul>
<li>Çoğunluk referansı, en sık sınıfı tahmin eder. Olasılık çıktısı eğitim sınıf oranıdır.</li>
<li>Lojistik Regresyon: C=1, lbfgs çözücü, en fazla 3000 iterasyon.</li>
<li>Karar Ağacı: max_depth=8, min_samples_leaf=20, random_state=42.</li>
<li>Parametreler ilk deney için önceden seçildi. Bu aşamada parametre araması veya eşik optimizasyonu yapılmadı.</li>
<li>İptal olasılığı 0,5 üzerindeyse sınıf 1; eşitlikte sınıf 0 tahmin edilir.</li>
<li>Her modelde ön işleme yalnızca eğitim verisinde fit edildi. Aynı özellik politikası ve aynı doğrulama kümesi kullanıldı.</li>
</ul></section><section><h2>Ölçütleri okuma</h2><ul>
<li>Accuracy: tüm doğru tahminlerin oranı.</li>
<li>Precision: iptal tahminlerinin ne kadarı gerçekten iptal?</li>
<li>Recall: gerçekleşen iptallerin ne kadarı yakalandı?</li>
<li>F1: precision ve recall'un harmonik ortalaması.</li>
<li>ROC-AUC: farklı eşiklerde sınıfları sıralama başarısı.</li>
<li>Average Precision (AP): precision–recall ilişkisini olasılık sıralaması üzerinden özetler.</li>
</ul><p>Çoğunluk modeli iptal tahmini üretmediği için precision tanımsızdır; tabloda zero_division=0 kuralıyla 0 gösterilir.
Recall ve F1 değeri de 0 olur. Brier skoru ve log loss metrics.csv dosyasında ayrıca kaydedildi; daha düşük değerler tercih edilir.</p></section>
<section><h2>Hataların sayısı</h2><p>TN doğru iptal-değil, FP yanlış iptal alarmı, FN gözden kaçan iptal, TP doğru yakalanan iptaldir.</p>"""
    content += errors + figures + """</section><section><h2>Değerlendirmenin kapsamı</h2>
<p>Sonuçlar iki otelin bu kayıtları ve gruplu rastgele ayrım için geçerlidir. Yüksek eğitim skoru ile daha düşük doğrulama skoru
arasındaki fark, genelleme açısından incelenecektir. Tablolar tek başına istatistiksel üstünlük kanıtı değildir.</p>
<p>Sonraki aşamada eğitim içinde gruplu çapraz doğrulama, parametre araması ve ek model karşılaştırmaları yapılacaktır.
Ön işleme her kat içinde yeniden öğrenilecektir. Test kümesi model seçimi tamamlandıktan sonra nihai değerlendirmede kullanılacaktır.</p>
<h2>Tekrar çalıştırma</h2><p><code>Run_Modeling.ps1</code> eğitimi ve rapor üretimini yeniden çalıştırır.
<code>05_Ilk_Modeller.ipynb</code> açıklamaları, hesaplanan tabloları ve grafikleri gösterir.
Kaydedilen joblib dosyaları ön işleme ve sınıflandırıcıyı birlikte içerir; yükleme sırasında
<code>04_Preprocessing</code> klasörü Python modül yolunda bulunmalıdır.</p></section></main></html>"""
    (output / "05_Modelleme_Raporu.html").write_text(content, encoding="utf-8")


def run(project_root=None):
    root = Path(project_root) if project_root else ROOT
    output = root / "05_Modeling"
    output.mkdir(exist_ok=True)
    metadata = json.loads((root / "data/splits/split_metadata.json").read_text(encoding="utf-8-sig"))
    train = read_split(root, "train", metadata)
    validation = read_split(root, "validation", metadata)
    X_train, y_train = train.drop(columns="is_canceled"), train["is_canceled"].to_numpy()
    X_validation, y_validation = validation.drop(columns="is_canceled"), validation["is_canceled"].to_numpy()
    manifest = pd.read_csv(root / "data/splits/split_manifest.csv")
    source_rows = manifest.loc[manifest["split"].eq("validation"), "source_row"].to_numpy()
    assert len(source_rows) == len(validation) and len(np.unique(source_rows)) == len(source_rows)
    predictions = {}
    prediction_table = pd.DataFrame({"source_row": source_rows, "is_canceled": y_validation})
    records, checks, configurations = [], {}, {}

    for model_id, (name, classifier) in MODELS.items():
        print(f"Training {model_id}...", flush=True)
        pipeline = Pipeline([("preprocessing", build_preprocessor()), ("classifier", classifier)])
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
        configurations[model_id] = classifier.get_params()
        for split, X, y in [("train", X_train, y_train), ("validation", X_validation, y_validation)]:
            probability = pipeline.predict_proba(X)[:, 1]
            assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
            result = evaluate(y, probability)
            assert result["tn"] + result["fp"] + result["fn"] + result["tp"] == len(y)
            assert result["fn"] + result["tp"] == int(y.sum())
            records.append({"model_id": model_id, "model": name, "split": split,
                            "rows": len(y), "fit_seconds": fit_seconds, **result})
            if split == "validation":
                predictions[model_id] = probability
                prediction_table[model_id + "_probability"] = probability
                prediction_table[model_id + "_prediction"] = (probability > 0.5).astype(int)
        filename = output / f"{model_id}_pipeline.joblib"
        joblib.dump(pipeline, filename)
        restored = joblib.load(filename)
        sample = X_validation.head(25)
        np.testing.assert_allclose(restored.predict_proba(sample), pipeline.predict_proba(sample), rtol=0, atol=0)
        np.testing.assert_array_equal(restored.predict(sample), (restored.predict_proba(sample)[:, 1] > 0.5).astype(int))
        checks[model_id] = {"saved_pipeline_roundtrip": True, "finite_probabilities": True,
                            "confusion_counts_reconciled": True}
        print(f"Finished {model_id} in {fit_seconds:.2f}s", flush=True)

    metrics = pd.DataFrame(records)
    metrics.to_csv(output / "metrics.csv", index=False, encoding="utf-8-sig")
    prediction_table.to_csv(output / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    validation_metrics = metrics.loc[metrics["split"].eq("validation")]
    best = validation_metrics.sort_values("f1", ascending=False).iloc[0]
    summary = {
        "train_rows": len(train), "validation_rows": len(validation),
        "positive_label": 1, "decision_rule": "probability > 0.5",
        "comparison_metric": "validation F1", "hyperparameters": configurations,
        "highest_validation_f1": {"model_id": best.model_id, "model": best.model, "f1": best.f1},
        "validation_results": validation_metrics.to_dict(orient="records"),
        "checks": checks, "sklearn_version": sklearn.__version__,
        "split_hashes": {item["split"]: item["sha256"] for item in metadata["splits"] if item["split"] in ["train", "validation"]},
    }
    (output / "modeling_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    draw_charts(output, metrics, y_validation, predictions)
    write_report(output, metrics, summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run()
