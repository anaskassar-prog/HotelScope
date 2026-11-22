"""Frozen holdout evaluation. No fitting, threshold search or feature selection."""
from pathlib import Path
import sys, json, hashlib, base64
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, precision_recall_curve
ROOT = Path(__file__).resolve().parents[1]
for folder in ["04_Preprocessing", "06_Model_Tuning", "07_Threshold_Analysis", "08_Model_Interpretation"]:
    sys.path.insert(0, str(ROOT/folder))
from preprocessing import read_split
from analyze_threshold import evaluate_threshold, predict_bookings
from interpret_model import group_errors

OUT = ROOT/"09_Final_Evaluation"
POLICY_HASH = "04c227ee0787e1eacb94d8b5944bd9fa7fa9103d9d98bb241c1235dd007322ae"
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(y,p,t):
    return {**evaluate_threshold(y,p,t), "roc_auc":roc_auc_score(y,p),
            "average_precision":average_precision_score(y,p), "brier_score":brier_score_loss(y,p)}
def records(df):
    return json.loads(df.to_json(orient="records",force_ascii=False))

def run():
    OUT.mkdir(exist_ok=True)
    policy_path=ROOT/"07_Threshold_Analysis/decision_policy.joblib"
    assert digest(policy_path)==POLICY_HASH, "Frozen policy changed"
    policy=joblib.load(policy_path)
    assert policy["threshold"]==0.36 and policy["model_id"]=="hist_gradient_boosting"
    model_paths={name:ROOT/f"06_Model_Tuning/{name}_tuned_pipeline.joblib"
                 for name in ["logistic","tree","random_forest"]}
    hashes={name:digest(p) for name,p in model_paths.items()}
    protocol={
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "selected_model":"hist_gradient_boosting", "selected_threshold":0.36,
        "decision_rule":"probability > threshold", "policy_sha256":POLICY_HASH,
        "comparison_models_sha256":hashes,
        "comparison_threshold":0.5,
        "comparison_only":"No model selection using test results",
        "subgroups":["hotel","lead_time_band","market_segment","distribution_channel","arrival_date_month","arrival_date_year"],
        "bootstrap":{"unit":"exact identical test CSV lines","repeats":1000,"seed":42,
                     "metrics":["accuracy","precision","recall","f1"],"interval":"percentile 2.5%-97.5%"},
        "no_refitting":True
    }
    # Persist the analysis choices before loading test observations.
    protocol_file=OUT/"evaluation_protocol.json"
    if protocol_file.exists():
        old=json.loads(protocol_file.read_text(encoding="utf-8"))
        assert {k:v for k,v in old.items() if k!="created_utc"}=={k:v for k,v in protocol.items() if k!="created_utc"}
    else:
        protocol_file.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    metadata=json.loads((ROOT/"data/splits/split_metadata.json").read_text(encoding="utf-8-sig"))
    test=read_split(ROOT,"test",metadata)
    y=test.is_canceled.to_numpy()
    prediction=predict_bookings(test.drop(columns="is_canceled"),policy)
    p=prediction.cancellation_probability.to_numpy()
    pred=prediction.prediction.to_numpy()
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    score=metrics(y,p,policy["threshold"])
    manifest=pd.read_csv(ROOT/"data/splits/split_manifest.csv")
    source=manifest.loc[manifest.split.eq("test"),"source_row"].to_numpy()
    assert len(source)==len(test) and len(np.unique(source))==len(test)
    assert set(source).isdisjoint(manifest.loc[manifest.split.ne("test"),"source_row"])
    forecasts=pd.DataFrame({"source_row":source,"is_canceled":y,"probability":p,"prediction":pred})
    forecasts["error_type"]=np.select([(y==0)&(pred==1),(y==1)&(pred==0),(y==1)&(pred==1)],["FP","FN","TP"],default="TN")
    forecasts.to_csv(OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    comparison=[{"model":"hist_gradient_boosting","policy":"selected_0.36",**score},
                {"model":"hist_gradient_boosting","policy":"reference_0.50",**metrics(y,p,0.5)}]
    for name,mpath in model_paths.items():
        model_policy={"pipeline":joblib.load(mpath),"threshold":0.5}
        prob=predict_bookings(test.drop(columns="is_canceled"),model_policy).cancellation_probability.to_numpy()
        comparison.append({"model":name,"policy":"reference_0.50",**metrics(y,prob,0.5)})
        print("Evaluated "+name,flush=True)
    train_meta=next(x for x in metadata["splits"] if x["split"]=="train")
    prior=np.full(len(y),train_meta["canceled"]/train_meta["rows"])
    comparison.append({"model":"dummy_prior","policy":"reference_0.50",**metrics(y,prior,0.5)})
    comparison=pd.DataFrame(comparison)
    comparison.to_csv(OUT/"test_model_comparison.csv",index=False,encoding="utf-8-sig")
    val=pd.read_csv(ROOT/"07_Threshold_Analysis/validation_predictions.csv")
    val_score=metrics(val.is_canceled.to_numpy(),val.probability.to_numpy(),0.36)
    development=pd.DataFrame([{"split":"validation",**val_score},{"split":"test",**score}])
    development.to_csv(OUT/"validation_test_comparison.csv",index=False,encoding="utf-8-sig")
    frame=test.copy()
    frame["probability"]=p
    frame["lead_time_band"]=pd.cut(frame.lead_time,[-1,7,30,90,180,365,np.inf],
                                   labels=["0-7","8-30","31-90","91-180","181-365","366+"])
    groups=pd.concat([group_errors(frame,d,0.36,score) for d in protocol["subgroups"]],ignore_index=True)
    groups.to_csv(OUT/"test_subgroup_metrics.csv",index=False,encoding="utf-8-sig")
    # Cluster bootstrap resamples distinct complete CSV lines, retaining every duplicate copy.
    lines=(ROOT/"data/splits/test.csv").read_text(encoding="utf-8-sig").splitlines()[1:]
    assert len(lines)==len(y)
    unique,ids=np.unique(lines,return_inverse=True)
    contributions=np.zeros((len(unique),4),dtype=np.int64)
    codes=np.select([(y==0)&(pred==0),(y==0)&(pred==1),(y==1)&(pred==0)],[0,1,2],default=3)
    np.add.at(contributions,(ids,codes),1)
    np.testing.assert_array_equal(contributions.sum(axis=0),[score[k] for k in ["tn","fp","fn","tp"]])
    rng=np.random.default_rng(42)
    bootstrap=[]
    for _ in range(1000):
        tn,fp,fn,tp=contributions[rng.integers(0,len(unique),len(unique))].sum(axis=0)
        bootstrap.append([(tn+tp)/(tn+fp+fn+tp),tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn)])
    bootstrap=pd.DataFrame(bootstrap,columns=["accuracy","precision","recall","f1"])
    bootstrap.to_csv(OUT/"cluster_bootstrap_metrics.csv",index=False)
    intervals=pd.DataFrame([{"metric":k,"estimate":score[k],"lower_95":bootstrap[k].quantile(.025),
                            "upper_95":bootstrap[k].quantile(.975)} for k in bootstrap])
    intervals.to_csv(OUT/"test_confidence_intervals.csv",index=False)
    assert digest(policy_path)==POLICY_HASH
    assert all(digest(model_paths[k])==v for k,v in hashes.items())
    summary={
        "test_rows":len(test),"test_unique_exact_groups":len(unique),"test_canceled":int(y.sum()),
        "model_id":policy["model_id"],"threshold":0.36,"metrics":score,
        "validation_metrics":val_score,"intervals":records(intervals),
        "policy_sha256":POLICY_HASH,"test_sha256":digest(ROOT/"data/splits/test.csv"),
        "checks":{"policy_unchanged":True,"comparison_models_unchanged":True,"split_hash_verified":True,
                  "subgroups_reconciled":True,"no_fit_called":True,"source_rows_disjoint":True},
        "limitations":["Random grouped split, not a future-time deployment test.",
                       "Bootstrap is conditional on a fixed fitted model, excludes training and selection uncertainty.",
                       "Exact duplicates grouped; unknown customer or travel-party dependence may remain.",
                       "Test has now been inspected; further tuning needs fresh independent evaluation."]
    }
    (OUT/"final_evaluation_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    make_report(score,comparison,development,groups,intervals,y,p,summary)
    print(json.dumps(summary,ensure_ascii=True),flush=True)

def make_report(score,comparison,development,groups,intervals,y,p,summary):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    matrix=np.array([[score["tn"],score["fp"]],[score["fn"],score["tp"]]])
    ax.imshow(matrix,cmap="Blues")
    for (i,j),n in np.ndenumerate(matrix):
        ax.text(j,i,f"{n:,}",ha="center",va="center",fontsize=22,color="white" if n>matrix.max()/2 else "#18364a")
    ax.set_xticks([0,1],["İptal değil","İptal"]); ax.set_yticks([0,1],["İptal değil","İptal"])
    ax.set(xlabel="Tahmin",ylabel="Gerçek",title="Test karışıklık matrisi · eşik 0,36")
    fig.savefig(OUT/"test_confusion_matrix.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    fpr,tpr,_=roc_curve(y,p)
    axes[0].plot(fpr,tpr,color="#008489",label=f'ROC-AUC {score["roc_auc"]:.4f}')
    axes[0].plot([0,1],[0,1],"--",color="gray")
    axes[0].set(xlabel="Yanlış pozitif oranı",ylabel="Recall",title="Test ROC")
    precision,recall,_=precision_recall_curve(y,p)
    axes[1].plot(recall,precision,color="#008489",label=f'AP {score["average_precision"]:.4f}')
    axes[1].axhline(y.mean(),ls="--",color="gray",label=f"İptal oranı {y.mean():.3f}")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Test precision–recall")
    for ax in axes:
        ax.set_xlim(0,1); ax.set_ylim(0,1.03); ax.legend(); ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"test_roc_pr.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained")
    names=["accuracy","precision","recall","f1"]
    for i,row in enumerate(development.itertuples()):
        bars=ax.bar(np.arange(4)+(i-.5)*.34,[getattr(row,k) for k in names],.33,
                    label=row.split,color=["#1e415d","#008489"][i])
        ax.bar_label(bars,fmt="%.3f",padding=3)
    ax.set_xticks(np.arange(4),names); ax.set_ylim(0,1.1); ax.legend()
    ax.set(title="Sabit model · doğrulama ve test",ylabel="Skor")
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"validation_test_metrics.png",dpi=150); plt.close(fig)
    lead=groups.loc[groups.dimension.eq("lead_time_band")].set_index("category").reindex(["0-7","8-30","31-90","91-180","181-365","366+"])
    fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained")
    bars=ax.bar(lead.index,lead.recall,color="#008489")
    ax.bar_label(bars,labels=[f"{r:.1%}\n{int(t)}/{int(n)}" for r,t,n in zip(lead.recall,lead.tp,lead.actual_cancellations)],padding=4)
    ax.set_ylim(0,1.2); ax.set(xlabel="Rezervasyon–varış süresi (gün)",ylabel="Recall",title="Test: yakalanan iptal / gerçek iptal")
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"test_subgroup_recall.png",dpi=150); plt.close(fig)
    def table(df):
        return "<div class='scroll'>"+df.to_html(index=False,border=0,float_format=lambda v:f"{v:.4f}",na_rep="—")+"</div>"
    page="""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aşama 9 · Nihai test değerlendirmesi</title><style>body{font:16px/1.65 'Segoe UI',sans-serif;background:#f3f6f8;color:#203345;margin:0}main{max-width:1150px;margin:auto;padding:28px}section{background:white;padding:26px;margin:20px 0;border-radius:12px}h1{font-size:32px}h2{font-size:24px}img{max-width:100%;height:auto}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}</style><main>
<section><p>Hotel Booking Demand · Aşama 9</p><h1>Nihai test değerlendirmesi</h1>"""
    page+=f'<p>{summary["test_rows"]:,} test rezervasyonu; {summary["test_canceled"]:,} gerçek iptal. Önceden seçilen model Histogram Gradient Boosting, karar eşiği 0,36.</p>'
    page+="""<p>Model yalnızca eğitim kümesinde öğrenildi. Eşik eğitim OOF tahminlerinden seçildi.
Test açılmadan önce protokol kaydedildi. Bu aşamada yeniden eğitim, özellik seçimi veya eşik araması yapılmadı.
Karşılaştırma modelleri daha önce kaydedilen modellerdir; test sıralamasına göre model değiştirilmeyecektir.</p></section>"""
    page+="<section><h2>Doğrulama ve test</h2>"+table(development)+"</section>"
    page+="<section><h2>Sabit modellerin test karşılaştırması</h2><p>Referans modeller 0,50; seçilen politika 0,36 eşiğindedir. ROC-AUC ve AP eşikten bağımsızdır. Eşik farkı precision/recall dengesini etkiler.</p>"+table(comparison)+"</section>"
    page+="<section><h2>Yaklaşık %95 güven aralıkları</h2><p>1.000 küme bootstrap tekrarı, tohum 42. Aynı CSV satırının tüm kopyaları birlikte örneklendi. Aralıklar sabit eğitilmiş modele koşulludur; eğitim ve model seçimi belirsizliğini içermez. Farklı müşteriler arasındaki bilinmeyen bağımlılık ölçülemez.</p>"+table(intervals)+"</section>"
    page+="<section><h2>Grafikler</h2>"
    for name in ["test_confusion_matrix.png","test_roc_pr.png","validation_test_metrics.png","test_subgroup_recall.png"]:
        encoded=base64.b64encode((OUT/name).read_bytes()).decode("ascii")
        page+=f'<img alt="{name}" src="data:image/png;base64,{encoded}">'
    page+="</section><section><h2>Alt gruplar</h2><p>En az 200 kayıt, 30 iptal ve 30 iptal edilmeyen kayıt karşılaştırmaya uygun kabul edildi. Bu eşikler anlamlılık testi değildir. Boyutlar örtüşür; farklı boyutların sayıları toplanamaz.</p>"
    page+=table(groups[["dimension","category","bookings","actual_cancellations","tp","fn","fp","precision","recall","f1","eligible_for_comparison"]])+"</section>"
    page+="""<section><h2>Sonuçların kapsamı</h2><p>Bu sonuç, aynı veri kaynağından rastgele ayrılmış ve tam kopyaları gruplandırılmış test kümesindeki performanstır.
Gelecekteki tarihlere veya başka otellere genelleme kanıtı değildir. Ayrı bir zaman temelli deney gelecekte yapılabilir.</p>
<p>Test artık incelenmiştir. Bu sonuçlara göre yapılacak değişiklikler geliştirme sayılır ve yeni bağımsız değerlendirme gerektirir.
Ülke/acente gibi girdilerin kullanılabilirliği ve veri toplama zamanı varsayımları önceki aşamalardaki sınırlamalarla birlikte okunmalıdır.</p>
<h2>Üç kişilik sunum</h2><p>1. kişi: veri hazırlığı, kopya grupları ve veri sızıntısını önleme.
2. kişi: modeller, gruplu çapraz doğrulama ve eğitim OOF eşik seçimi.
3. kişi: test sonuçları, hata analizi ve sınırlamalar.</p>
<p>Run_Final_Evaluation.ps1 sonuçları aynı sabit dosyalardan yeniden üretir. Notebook kayıtlı sonuçları denetler ve gösterir.</p></section></main></html>"""
    (OUT/"09_Nihai_Test_Raporu.html").write_text(page,encoding="utf-8")
if __name__=="__main__":
    run()
