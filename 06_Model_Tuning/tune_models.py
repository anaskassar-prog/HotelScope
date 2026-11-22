"""Grouped cross-validation and tuning using training data only."""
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
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_Preprocessing"))
sys.path.insert(0, str(ROOT / "05_Modeling"))
from preprocessing import build_preprocessor, read_split
from train_models import evaluate

LABELS = {
    "logistic": "Lojistik Regresyon", "tree": "Karar Ağacı",
    "random_forest": "Random Forest", "hist_gradient_boosting": "Histogram Gradient Boosting",
}


def to_dense(X):
    """Histogram boosting consumes dense features; allocate float32 to limit memory."""
    return X.toarray().astype(np.float32) if sparse.issparse(X) else np.asarray(X, dtype=np.float32)


def search_definitions():
    return {
        "logistic": (
            LogisticRegression(max_iter=3000, solver="lbfgs", random_state=42),
            {"classifier__C": [0.1, 1.0], "classifier__class_weight": [None, "balanced"]},
        ),
        "tree": (
            DecisionTreeClassifier(random_state=42),
            {"classifier__max_depth": [8, 14, None], "classifier__min_samples_leaf": [5, 20]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=150, n_jobs=2, random_state=42),
            {"classifier__max_depth": [16, None], "classifier__min_samples_leaf": [1, 5]},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                learning_rate=0.1, early_stopping=False, random_state=42,
            ),
            {"classifier__max_iter": [150, 250], "classifier__max_leaf_nodes": [15, 31]},
        ),
    }


def make_pipeline(model_id, classifier):
    steps = [("preprocessing", build_preprocessor())]
    if model_id == "hist_gradient_boosting":
        steps.append(("dense", FunctionTransformer(to_dense, accept_sparse=True)))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def write_artifacts(output, cv_summary, validation_metrics, baseline, summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    names = [LABELS[name].replace("Histogram Gradient Boosting", "Histogram\nGradient Boosting")
             for name in cv_summary["model_id"]]
    positions = np.arange(len(names))
    axes[0].bar(positions, cv_summary["cv_f1_mean"], yerr=cv_summary["cv_f1_std"],
                capsize=5, color="#008489")
    axes[0].set_title("3 katlı gruplu CV — F1 ortalaması ± std")
    axes[1].bar(positions, validation_metrics["f1"], color="#c87524")
    axes[1].set_title("Sabit doğrulama kümesi — F1")
    for ax, values in zip(axes, [cv_summary["cv_f1_mean"], validation_metrics["f1"]]):
        ax.set_xticks(positions, names, rotation=15, ha="right")
        ax.set_ylim(0, 1.04)
        ax.set_ylabel("F1")
        ax.spines[["top", "right"]].set_visible(False)
        for i, value in enumerate(values):
            ax.text(i, value + 0.035, f"{value:.3f}", ha="center")
    fig.savefig(output / "cv_validation_comparison.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for ax, row in zip(axes.flat, validation_metrics.itertuples()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=summary["validation_rows"])
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=14,
                    color="white" if value > summary["validation_rows"] * 0.5 else "#18364a")
        ax.set_xticks([0, 1], ["İptal değil", "İptal"])
        ax.set_yticks([0, 1], ["İptal değil", "İptal"])
        ax.set(xlabel="Tahmin", ylabel="Gerçek", title=LABELS[row.model_id])
    fig.suptitle("Ayarlanan modeller — doğrulama hata matrisleri")
    fig.savefig(output / "tuned_confusion_matrices.png", dpi=160)
    plt.close(fig)

    comparisons = []
    for model_id in ["logistic", "tree"]:
        old = baseline.loc[(baseline.model_id == model_id) & (baseline.split == "validation")].iloc[0]
        new = validation_metrics.loc[validation_metrics.model_id == model_id].iloc[0]
        comparisons.append({
            "model": LABELS[model_id], "baseline_f1": old.f1, "tuned_f1": new.f1,
            "f1_change": new.f1 - old.f1,
            "baseline_recall": old.recall, "tuned_recall": new.recall,
        })
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(output / "baseline_vs_tuned.csv", index=False, encoding="utf-8-sig")
    selected = summary["selected_by_cv"]
    tables = [
        cv_summary[["model", "candidates", "cv_f1_mean", "cv_f1_std", "cv_roc_auc_mean"]],
        validation_metrics[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]],
        comparison,
    ]
    table_html = [table.to_html(index=False, float_format=lambda v: f"{v:.4f}", border=0) for table in tables]
    images = ""
    for name in ["cv_validation_comparison.png", "tuned_confusion_matrices.png"]:
        encoded = base64.b64encode((output / name).read_bytes()).decode("ascii")
        images += f'<img alt="{name}" src="data:image/png;base64,{encoded}">'
    parameter_rows = "".join(
        "<tr><td>" + html.escape(row["model"]) + "</td><td><code>" +
        html.escape(json.dumps(row["best_params"], ensure_ascii=False)) + "</code></td></tr>"
        for row in summary["cv_results"]
    )
    page = """<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Aşama 6 — Model iyileştirme</title>
<style>body{font:16px/1.65 "Segoe UI",Arial,sans-serif;color:#203345;background:#f4f6f8;margin:0}
main{max-width:1180px;margin:auto;padding:30px}section{background:white;padding:26px;margin:20px 0;border-radius:12px}
h1{font-size:30px}h2{font-size:23px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:9px;border-bottom:1px solid #dce3e8;text-align:right}td:first-child,th:first-child{text-align:left}
img{width:100%;height:auto;margin:15px 0}code{overflow-wrap:anywhere}</style><main><section>
<p>Hotel Booking Demand · Aşama 6</p><h1>Gruplu çapraz doğrulama ve model iyileştirme</h1>
<p>83.573 eğitim satırında 3 katlı StratifiedGroupKFold kullanıldı. 18 parametre birleşimi için 54 CV eğitimi
ve seçilen dört model için tüm eğitim kümesinde dört yeniden eğitim yapıldı. Her katta ön işleme yalnızca o katın
eğitim verisinde fit edildi. Tamamen aynı ham satırlar aynı katta tutuldu.</p>
<p>Her model ailesinde parametreler ortalama CV F1 üzerinden seçildi. Aynı üç kat bütün adaylarda kullanıldı.</p>"""
    page += table_html[0] + f'<p>Doğrulama sonuçları görülmeden CV F1 ile seçilen aday: <strong>{html.escape(LABELS[selected])}</strong>.</p></section>'
    page += "<section><h2>Seçilen parametreler</h2><table><tr><th>Model</th><th>Parametreler</th></tr>" + parameter_rows + "</table>"
    page += """<p>Random Forest her adayda 150 ağaç kullanır. Histogram Gradient Boosting, Gradient Boosting ailesinin histogram tabanlı uygulamasıdır;
learning_rate=0,1 ve early_stopping=False kullanıldı. Böylece iç erken durdurma için ayrıca rastgele satır ayrımı oluşmaz.
Arama alanı ilk iyileştirme deneyi için seçildi; bütün olası ayarları kapsamaz.</p></section><section><h2>Sabit doğrulama sonuçları</h2>
<p>CV aramaları tamamlandıktan sonra dört seçili model aynı 17.922 doğrulama rezervasyonunda değerlendirildi.
Karar kuralı olasılık >0,5. Pozitif sınıf iptaldir.</p>"""
    page += table_html[1] + images + "</section><section><h2>Başlangıç modelleriyle karşılaştırma</h2>" + table_html[2]
    page += """</section><section><h2>Yorumlama sınırları</h2><p>Grafikteki hata çubukları üç kat arasındaki standart sapmadır;
güven aralığı değildir. Aramada en iyi CV ayarı seçildiği için seçilmiş CV skoru iyimser olabilir.
Sabit doğrulama kümesi ayrı bir kontrol sağlar; daha önceki geliştirme aşamalarında da kullanılmıştır.
Nihai test değerlendirmesi model ve eşik kararı tamamlandıktan sonra yapılacaktır.</p>
<p>Gruplar tamamen aynı ham satırlara dayanır. Aynı müşterinin farklı rezervasyonlarını tanımlayan bir müşteri kimliği mevcut değildir.
Sonuçların farklı zaman dilimlerine genellenmesi ayrı bir zamansal deney gerektirir.</p>
<h2>Çalıştırma</h2><p><code>Run_Tuning.ps1</code> aramaları yeniden çalıştırır.
<code>06_Model_Iyilestirme.ipynb</code> hesaplanan sonuçları ve kontrolleri gösterir.
Pipeline dosyalarını yüklemek için 04_Preprocessing ve 06_Model_Tuning klasörleri Python modül yoluna eklenmelidir.
Bu işlem notebook içinde yapılır.</p></section></main></html>"""
    (output / "06_Model_Iyilestirme_Raporu.html").write_text(page, encoding="utf-8")


def run(project_root=None):
    root = Path(project_root) if project_root else ROOT
    output = root / "06_Model_Tuning"
    output.mkdir(exist_ok=True)
    metadata = json.loads((root / "data/splits/split_metadata.json").read_text(encoding="utf-8-sig"))
    train = read_split(root, "train", metadata)
    X = train.drop(columns="is_canceled")
    y = train["is_canceled"].to_numpy()
    groups = pd.util.hash_pandas_object(train, index=False).to_numpy(dtype=np.uint64)
    assert len(np.unique(groups)) == len(train.drop_duplicates())
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    folds = list(splitter.split(X, y, groups))
    assignments = np.full(len(train), -1, dtype=np.int8)
    audits = []
    for fold, (fit_indices, holdout_indices) in enumerate(folds):
        assert not np.intersect1d(groups[fit_indices], groups[holdout_indices]).size
        assert not np.intersect1d(fit_indices, holdout_indices).size
        assert np.all(assignments[holdout_indices] == -1)
        assignments[holdout_indices] = fold
        audits.append({
            "fold": fold, "fit_rows": len(fit_indices), "holdout_rows": len(holdout_indices),
            "fit_cancellation_rate": float(y[fit_indices].mean()),
            "holdout_cancellation_rate": float(y[holdout_indices].mean()), "group_overlap": 0,
        })
    assert (assignments >= 0).all()
    manifest = pd.read_csv(root / "data/splits/split_manifest.csv")
    source_rows = manifest.loc[manifest["split"].eq("train"), "source_row"].to_numpy()
    assert len(source_rows) == len(train)
    pd.DataFrame({"source_row": source_rows, "holdout_fold": assignments, "group_id": groups}).to_csv(
        output / "cv_fold_assignments.csv", index=False,
    )
    pd.DataFrame(audits).to_csv(output / "cv_fold_audit.csv", index=False)
    scorers = {
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "roc_auc": "roc_auc",
    }
    cv_records = []
    for model_id, (classifier, parameters) in search_definitions().items():
        print(f"START {model_id}", flush=True)
        search = GridSearchCV(
            make_pipeline(model_id, classifier), parameters, cv=folds,
            scoring=scorers, refit="f1", n_jobs=1, error_score="raise",
            return_train_score=True, verbose=2,
        )
        started = time.perf_counter()
        with threadpool_limits(limits=2), warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            search.fit(X, y)
        elapsed = time.perf_counter() - started
        results = pd.DataFrame(search.cv_results_)
        results.to_csv(output / f"{model_id}_cv_results.csv", index=False, encoding="utf-8-sig")
        best_index = search.best_index_
        row = {
            "model_id": model_id, "model": LABELS[model_id], "candidates": len(results),
            "cv_f1_mean": float(results.loc[best_index, "mean_test_f1"]),
            "cv_f1_std": float(results.loc[best_index, "std_test_f1"]),
            "cv_train_f1_mean": float(results.loc[best_index, "mean_train_f1"]),
            "cv_roc_auc_mean": float(results.loc[best_index, "mean_test_roc_auc"]),
            "best_params": search.best_params_, "elapsed_seconds": elapsed,
        }
        cv_records.append(row)
        joblib.dump(search.best_estimator_, output / f"{model_id}_tuned_pipeline.joblib", compress=3)
        print("FINISHED " + model_id + " " + json.dumps(row, ensure_ascii=True), flush=True)
    cv_summary = pd.DataFrame(cv_records)
    cv_summary.to_csv(output / "cv_summary.csv", index=False, encoding="utf-8-sig")
    selected = max(cv_records, key=lambda row: row["cv_f1_mean"])["model_id"]
    # Fix the CV choice before opening validation data.
    (output / "cv_selection.json").write_text(
        json.dumps({"selected_model_id": selected, "criterion": "mean grouped CV F1"}, indent=2), encoding="utf-8",
    )
    validation = read_split(root, "validation", metadata)
    X_validation = validation.drop(columns="is_canceled")
    y_validation = validation["is_canceled"].to_numpy()
    validation_source = manifest.loc[manifest["split"].eq("validation"), "source_row"].to_numpy()
    assert len(validation_source) == len(validation)
    predictions = pd.DataFrame({"source_row": validation_source, "is_canceled": y_validation})
    validation_records = []
    for model_id in LABELS:
        model = joblib.load(output / f"{model_id}_tuned_pipeline.joblib")
        with threadpool_limits(limits=2):
            probability = model.predict_proba(X_validation)[:, 1]
            train_probability = model.predict_proba(X)[:, 1]
            restored_sample = model.predict_proba(X_validation.head(25))[:, 1]
        assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
        np.testing.assert_allclose(probability[:25], restored_sample, atol=1e-12, rtol=1e-12)
        metrics = evaluate(y_validation, probability)
        assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == len(validation)
        validation_records.append({
            "model_id": model_id, "model": LABELS[model_id],
            "training_f1": evaluate(y, train_probability)["f1"], **metrics,
        })
        predictions[model_id + "_probability"] = probability
        predictions[model_id + "_prediction"] = (probability > 0.5).astype(int)
    validation_metrics = pd.DataFrame(validation_records)
    validation_metrics.to_csv(output / "validation_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    summary = {
        "train_rows": len(train), "validation_rows": len(validation), "folds": 3,
        "unique_training_groups": int(len(np.unique(groups))),
        "candidate_count": int(cv_summary.candidates.sum()), "cv_fit_count": int(cv_summary.candidates.sum() * 3),
        "refit_count": len(cv_records), "group_overlap": 0, "seed": 42,
        "selected_by_cv": selected, "cv_results": cv_records, "validation_results": validation_records,
        "fold_audit": audits, "sklearn_version": sklearn.__version__,
        "split_hashes": {r["split"]: r["sha256"] for r in metadata["splits"] if r["split"] in ["train", "validation"]},
        "decision_rule": "probability > 0.5",
    }
    (output / "tuning_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    baseline = pd.read_csv(root / "05_Modeling/metrics.csv")
    write_artifacts(output, cv_summary, validation_metrics, baseline, summary)
    print("COMPLETE " + json.dumps(summary, ensure_ascii=True), flush=True)
    return summary


if __name__ == "__main__":
    # Import under a stable module name for serializing the dense conversion function.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tune_models import run as run_tuning
    run_tuning()
