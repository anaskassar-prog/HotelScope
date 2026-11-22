"""Permutation importance and validation error analysis for the frozen policy."""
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
from sklearn.metrics import roc_auc_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
for folder in ["04_Preprocessing", "06_Model_Tuning", "07_Threshold_Analysis"]:
    sys.path.insert(0, str(ROOT / folder))
from preprocessing import NUMERIC_RAW, CATEGORICAL, read_split
from analyze_threshold import evaluate_threshold, predict_bookings

LABELS = {
    "lead_time": "Rezervasyon–varış süresi", "arrival_date_year": "Varış yılı",
    "arrival_date_week_number": "Varış haftası", "arrival_date_day_of_month": "Ayın günü",
    "stays_in_weekend_nights": "Hafta sonu geceleri", "stays_in_week_nights": "Hafta içi geceleri",
    "adults": "Yetişkin sayısı", "children": "Çocuk sayısı", "babies": "Bebek sayısı",
    "is_repeated_guest": "Tekrar gelen müşteri", "previous_cancellations": "Önceki iptaller",
    "previous_bookings_not_canceled": "Önceki tamamlanan rezervasyonlar",
    "hotel": "Otel türü", "arrival_date_month": "Varış ayı", "meal": "Yemek paketi",
    "country": "Ülke kodu", "market_segment": "Pazar segmenti",
    "distribution_channel": "Dağıtım kanalı", "reserved_room_type": "Rezerve oda tipi",
    "customer_type": "Müşteri türü", "agent": "Acente kodu",
}


def records(frame):
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def group_errors(frame, dimension, threshold, baseline):
    rows = []
    for category, subset in frame.groupby(dimension, observed=True, dropna=False, sort=False):
        y = subset["is_canceled"].to_numpy()
        probability = subset["probability"].to_numpy()
        stats = evaluate_threshold(y, probability, threshold)
        positives = int(y.sum())
        negatives = len(y) - positives
        # Undefined rates are missing, so tiny or one-class groups remain interpretable.
        stats["precision"] = stats["tp"] / stats["alerts"] if stats["alerts"] else np.nan
        stats["recall"] = stats["tp"] / positives if positives else np.nan
        if 2 * stats["tp"] + stats["fp"] + stats["fn"] == 0:
            stats["f1"] = np.nan
        stats["false_positive_rate"] = stats["fp"] / negatives if negatives else np.nan
        rows.append({
            "dimension": dimension, "category": str(category), "bookings": len(y),
            "actual_cancellations": positives, "actual_not_canceled": negatives,
            "eligible_for_comparison": bool(len(y) >= 200 and positives >= 30 and negatives >= 30),
            **stats,
        })
    result = pd.DataFrame(rows)
    assert result.bookings.sum() == len(frame)
    for key in ["tn", "fp", "fn", "tp"]:
        assert result[key].sum() == baseline[key]
    return result


def create_report(output, importance, hotel_errors, all_groups, reliability, examples, summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    ax.barh(top["feature_label"], top["f1_drop_mean"], xerr=top["f1_drop_std"],
            color="#008489", capsize=3)
    ax.axvline(0, color="#777777", linewidth=1)
    ax.set(xlabel="F1 düşüşü — 5 karıştırmanın ortalaması ± std",
           title="Modelin dayandığı özellikler — doğrulama verisi")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "permutation_importance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    positions = np.arange(len(hotel_errors))
    for shift, metric, color in [(-0.18, "precision", "#1e415d"), (0.18, "recall", "#008489")]:
        bars = ax.bar(positions + shift, hotel_errors[metric], 0.34, color=color, label=metric)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(positions, [f"{r.category}\nn={r.bookings:,}" for r in hotel_errors.itertuples()])
    ax.set_ylim(0, 1.12)
    ax.set(ylabel="Skor", title="Otel türüne göre precision ve recall")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "hotel_error_comparison.png", dpi=160)
    plt.close(fig)

    lead = all_groups.loc[all_groups.dimension.eq("lead_time_band")].copy()
    order = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
    lead = lead.set_index("category").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    positions = np.arange(len(lead))
    for shift, metric, label, color in [
        (-0.18, "fn", "Kaçırılan iptal (FN)", "#c87524"),
        (0.18, "fp", "Yanlış alarm (FP)", "#1e415d"),
    ]:
        bars = ax.bar(positions + shift, lead[metric], 0.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.0f", padding=3)
    ax.set_xticks(positions, lead.category)
    ax.set_ylim(0, max(lead.fn.max(), lead.fp.max()) * 1.23)
    ax.set(xlabel="Rezervasyon–varış süresi (gün)", ylabel="Hata sayısı", title="Bekleme süresine göre hatalar")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "lead_time_errors.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    nonempty = reliability.loc[reliability.bookings.gt(0)]
    axes[0].plot([0, 1], [0, 1], "--", color="#888888", label="İdeal uyum")
    axes[0].plot(nonempty.mean_probability, nonempty.observed_cancellation_rate,
                 "o-", color="#008489", label="Model")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Ortalama tahmin olasılığı",
                ylabel="Gözlenen iptal oranı", title="Olasılık uyumu — 10 sabit aralık")
    axes[0].legend(frameon=False)
    axes[1].bar(reliability.bin_midpoint, reliability.bookings, width=0.085, color="#1e415d")
    axes[1].set(xlim=(0, 1), xlabel="Olasılık aralığının merkezi", ylabel="Rezervasyon sayısı",
                title="Aralıklardaki örneklem büyüklüğü")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "probability_reliability.png", dpi=160)
    plt.close(fig)

    figures = ""
    for name in ["permutation_importance.png", "hotel_error_comparison.png", "lead_time_errors.png", "probability_reliability.png"]:
        encoded = base64.b64encode((output / name).read_bytes()).decode("ascii")
        figures += f'<img alt="{name}" src="data:image/png;base64,{encoded}">'
    group_columns = ["dimension", "category", "bookings", "actual_cancellations", "precision", "recall", "f1", "fp", "fn", "eligible_for_comparison"]
    def table(frame):
        return frame.to_html(index=False, float_format=lambda x: f"{x:.4f}", na_rep="—", border=0)
    top_text = ", ".join(html.escape(s) for s in importance.head(5).feature_label)
    content = """<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aşama 8 — Model yorumlama</title><style>body{font:16px/1.65 "Segoe UI",Arial,sans-serif;color:#203345;background:#f4f6f8;margin:0}
main{max-width:1180px;margin:auto;padding:30px}section{background:white;padding:26px;margin:20px 0;border-radius:12px}h1{font-size:30px}h2{font-size:23px}
img{width:100%;height:auto;margin:16px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:9px;border-bottom:1px solid #dce3e8;text-align:right}
td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}summary{cursor:pointer;font-weight:600}code{overflow-wrap:anywhere}</style>
<main><section><p>Hotel Booking Demand · Aşama 8</p><h1>Model yorumlama ve hata analizi</h1>"""
    content += f'<p>Histogram Gradient Boosting, sabit eşik {summary["threshold"]:.2f}, doğrulama kümesi {summary["validation_rows"]:,} rezervasyon.</p>'
    content += f'<p>En yüksek ortalama F1 düşüşünü veren ilk beş girdi: <strong>{top_text}</strong>.</p>'
    content += """<p>21 ham özellik ayrı ayrı karıştırıldı; her özellik için beş tekrar yapıldı.
Karıştırma sonrası ön işleme hattı toplam kişi/gece gibi türetilmiş özellikleri yeniden hesaplar.
Önem = özgün skor − karıştırılmış skor. F1 eşik 0,36 ile, ROC-AUC olasılık sıralamasıyla hesaplandı.</p>
<p>Bu ölçüm modelin bu veri üzerindeki özelliğe bağımlılığını gösterir. Nedensel etki veya tek bir rezervasyonun açıklaması değildir.
İlişkili özellikler birbirinin bilgisini taşıyabilir; tek tek karıştırma önemlerini düşük gösterebilir veya alışılmadık birleşimler oluşturabilir.
Hata çubukları tekrarlar arasındaki standart sapmadır ve güven aralığı değildir.</p>
<p><a href="https://scikit-learn.org/stable/modules/permutation_importance.html">Yöntem kaynağı — scikit-learn Permutation feature importance</a></p></section>"""
    content += "<section><h2>Özellik önemleri</h2><div class='scroll'>" + table(importance) + "</div></section>"
    content += "<section><h2>Otel türüne göre sonuçlar</h2>" + table(hotel_errors[group_columns[1:]]) + figures + "</section>"
    weakest = all_groups.loc[all_groups.eligible_for_comparison].sort_values("recall").iloc[0]
    content += (
        '<section><h2>Öne çıkan zayıf grup</h2><p>'
        + html.escape(str(weakest.dimension)) + ' / ' + html.escape(str(weakest.category))
        + f': {int(weakest.bookings):,} rezervasyondaki {int(weakest.actual_cancellations):,} iptalin '
        + f'{int(weakest.tp):,} tanesi yakalandı. Recall %{weakest.recall * 100:.2f}; '
        + f'Accuracy %{weakest.accuracy * 100:.2f}. '
        + 'Grup içindeki genel doğruluk ile iptalleri yakalama oranı birlikte değerlendirilmelidir.</p></section>'
    )
    content += """<section><h2>Alt grup analizi</h2><p>Karşılaştırmaya uygunluk için en az 200 kayıt, 30 iptal ve 30 iptal edilmeyen kayıt arandı.
Bu sınırlar betimsel yorum için seçildi; istatistiksel anlamlılık testi değildir. Bütün gruplar aşağıda gösterilir.
Her boyut ayrı bir bölümlendirmedir; farklı boyutlardaki hata sayıları toplanamaz. Mutlak hata sayıları grup büyüklüğünden etkilenir; oranları ve paydaları birlikte okuyun. Tanımsız oranlar — ile gösterilir.</p>
<details><summary>Tüm alt grup tabloları</summary><div class="scroll">"""
    content += table(all_groups[group_columns]) + "</div></details></section>"
    content += """<section><h2>Örnek yanlış tahminler</h2><p>Beş yanlış alarm en yüksek olasılıktan, beş kaçırılan iptal en düşük olasılıktan seçildi.
Bunlar uç örneklerdir; tüm hataların temsili örneklemi değildir. Source_row özgün CSV içindeki sıfırdan başlayan veri satırını gösterir.</p><div class="scroll">"""
    content += table(examples) + "</div></section>"
    content += f'<section><h2>Olasılık uyumunu okuma</h2><p>Brier skoru {summary["brier_score"]:.4f}. Kalibrasyon grafiği, 10 eşit genişlikli olasılık aralığında ortalama tahmini gözlenen iptal oranıyla karşılaştırır. Her aralığın örneklem büyüklüğü ayrıca gösterilir. Bu aşamada model olasılıkları yeniden kalibre edilmedi.</p>'
    content += """<h2>Deneyin kapsamı ve çalıştırma</h2><p>Analiz kayıtlı model ve eşik üzerinde yapıldı. Özellik sıralamasına göre otomatik sütun silinmedi.
Doğrulama verisi geliştirme aşamalarında daha önce kullanılmıştır; son performans ölçümü ayrılmış test kümesinde yapılacaktır.</p>
<p><code>Run_Interpretation.ps1</code> analizi yeniden üretir. <code>08_Model_Yorumlama.ipynb</code> tabloları, grafikleri ve kontrolleri gösterir.
CSV dosyaları tüm tekrarları, alt grupları ve örnek hataları içerir.</p></section></main></html>"""
    (output / "08_Model_Yorumlama_Raporu.html").write_text(content, encoding="utf-8")


def run(project_root=None):
    root = Path(project_root) if project_root else ROOT
    output = root / "08_Model_Interpretation"
    output.mkdir(exist_ok=True)
    policy_path = root / "07_Threshold_Analysis/decision_policy.joblib"
    policy_hash = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    policy = joblib.load(policy_path)
    threshold = float(policy["threshold"])
    metadata = json.loads((root / "data/splits/split_metadata.json").read_text(encoding="utf-8-sig"))
    validation = read_split(root, "validation", metadata)
    X = validation.drop(columns="is_canceled")
    y = validation["is_canceled"].to_numpy()
    forecast = predict_bookings(X, policy)
    probability = forecast.cancellation_probability.to_numpy()
    predicted = forecast.prediction.to_numpy()
    recorded = pd.read_csv(root / "07_Threshold_Analysis/validation_predictions.csv")
    manifest = pd.read_csv(root / "data/splits/split_manifest.csv")
    source_rows = manifest.loc[manifest.split.eq("validation"), "source_row"].to_numpy()
    np.testing.assert_array_equal(recorded.source_row, source_rows)
    np.testing.assert_allclose(recorded.probability, probability, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(recorded.prediction_selected, predicted)
    baseline = evaluate_threshold(y, probability, threshold)
    baseline_auc = roc_auc_score(y, probability)
    rng = np.random.default_rng(42)
    permutations = [rng.permutation(len(validation)) for _ in range(5)]
    rows = []
    features = NUMERIC_RAW + CATEGORICAL
    for column in features:
        for repeat, permutation in enumerate(permutations):
            changed = X.copy()
            changed[column] = X[column].iloc[permutation].to_numpy()
            perturbed = predict_bookings(changed, policy).cancellation_probability.to_numpy()
            assert np.isfinite(perturbed).all()
            score = evaluate_threshold(y, perturbed, threshold)
            rows.append({
                "feature": column, "repeat": repeat + 1,
                "f1_shuffled": score["f1"], "f1_drop": baseline["f1"] - score["f1"],
                "roc_auc_shuffled": roc_auc_score(y, perturbed),
                "roc_auc_drop": baseline_auc - roc_auc_score(y, perturbed),
            })
        print(f"Finished permutation: {column}", flush=True)
    repeats = pd.DataFrame(rows)
    repeats.to_csv(output / "permutation_repeats.csv", index=False, encoding="utf-8-sig")
    importance = repeats.groupby("feature", sort=False).agg(
        f1_drop_mean=("f1_drop", "mean"), f1_drop_std=("f1_drop", lambda s: s.std(ddof=0)),
        roc_auc_drop_mean=("roc_auc_drop", "mean"), roc_auc_drop_std=("roc_auc_drop", lambda s: s.std(ddof=0)),
    ).reset_index().sort_values("f1_drop_mean", ascending=False)
    importance.insert(1, "feature_label", importance.feature.map(LABELS))
    importance.to_csv(output / "permutation_importance.csv", index=False, encoding="utf-8-sig")

    frame = validation.copy()
    frame["source_row"] = source_rows
    frame["probability"] = probability
    frame["prediction"] = predicted
    frame["error_type"] = np.select(
        [(y == 0) & (predicted == 1), (y == 1) & (predicted == 0),
         (y == 1) & (predicted == 1)], ["FP", "FN", "TP"], default="TN",
    )
    frame["lead_time_band"] = pd.cut(
        frame.lead_time, bins=[-1, 7, 30, 90, 180, 365, np.inf],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", "366+"],
    )
    dimensions = ["hotel", "lead_time_band", "market_segment", "distribution_channel", "arrival_date_month", "arrival_date_year"]
    groups = []
    for dimension in dimensions:
        table = group_errors(frame, dimension, threshold, baseline)
        table.to_csv(output / f"errors_by_{dimension}.csv", index=False, encoding="utf-8-sig")
        groups.append(table)
    all_groups = pd.concat(groups, ignore_index=True)
    all_groups.to_csv(output / "subgroup_metrics.csv", index=False, encoding="utf-8-sig")
    example_columns = [
        "source_row", "error_type", "probability", "is_canceled", "prediction",
        "hotel", "lead_time", "country", "market_segment", "arrival_date_year", "arrival_date_month",
        "stays_in_week_nights", "stays_in_weekend_nights", "previous_cancellations",
    ]
    examples = pd.concat([
        frame.loc[frame.error_type.eq("FP")].sort_values(["probability", "source_row"], ascending=[False, True]).head(5),
        frame.loc[frame.error_type.eq("FN")].sort_values(["probability", "source_row"], ascending=[True, True]).head(5),
    ])[example_columns]
    examples.to_csv(output / "error_examples.csv", index=False, encoding="utf-8-sig")
    frame[["source_row", "is_canceled", "probability", "prediction", "error_type"]].to_csv(
        output / "validation_error_labels.csv", index=False, encoding="utf-8-sig",
    )
    bins = pd.cut(probability, bins=np.linspace(0, 1, 11), include_lowest=True, labels=False)
    reliability = []
    for i in range(10):
        mask = bins == i
        reliability.append({
            "bin_lower": i / 10, "bin_upper": (i + 1) / 10, "bin_midpoint": (i + 0.5) / 10,
            "bookings": int(mask.sum()),
            "mean_probability": float(probability[mask].mean()) if mask.any() else np.nan,
            "observed_cancellation_rate": float(y[mask].mean()) if mask.any() else np.nan,
        })
    reliability = pd.DataFrame(reliability)
    assert reliability.bookings.sum() == len(validation)
    reliability.to_csv(output / "probability_reliability.csv", index=False, encoding="utf-8-sig")
    hotel_errors = all_groups.loc[all_groups.dimension.eq("hotel")]
    eligible = all_groups.loc[all_groups.eligible_for_comparison].sort_values("recall")
    assert hashlib.sha256(policy_path.read_bytes()).hexdigest() == policy_hash
    summary = {
        "model_id": policy["model_id"], "threshold": threshold,
        "validation_rows": len(validation), "baseline": baseline, "roc_auc": baseline_auc,
        "brier_score": brier_score_loss(y, probability), "features": len(features),
        "permutation_repeats": 5, "permutation_evaluations": len(repeats), "seed": 42,
        "top_features": records(importance.head(10)),
        "hotel_metrics": records(hotel_errors), "lowest_recall_eligible_groups": records(eligible.head(5)),
        "subgroup_comparison_rule": {"min_rows": 200, "min_canceled": 30, "min_not_canceled": 30},
        "policy_sha256": policy_hash,
        "validation_sha256": next(r["sha256"] for r in metadata["splits"] if r["split"] == "validation"),
        "checks": {"saved_predictions_match": True, "subgroup_counts_reconciled": True,
                   "reliability_counts_reconciled": True, "policy_file_unchanged": True},
    }
    (output / "interpretation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )
    create_report(output, importance, hotel_errors, all_groups, reliability, examples, summary)
    print("COMPLETE " + json.dumps(summary, ensure_ascii=True, allow_nan=False), flush=True)
    return summary


if __name__ == "__main__":
    run()
