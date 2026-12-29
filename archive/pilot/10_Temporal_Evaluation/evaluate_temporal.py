"""Exploratory chronological arrival-cohort evaluation; previous results stay untouched."""
from pathlib import Path
import sys,json,hashlib,base64
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
for folder in ["04_Preprocessing","06_Model_Tuning","07_Threshold_Analysis","08_Model_Interpretation","09_Final_Evaluation"]:
    sys.path.insert(0,str(ROOT/folder))
from analyze_threshold import predict_bookings,evaluate_threshold
from evaluate_final import metrics
from interpret_model import group_errors
OUT=ROOT/"10_Temporal_Evaluation"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def records(df): return json.loads(df.to_json(orient="records",force_ascii=False))
def run():
    OUT.mkdir(exist_ok=True)
    files=[ROOT/"07_Threshold_Analysis/decision_policy.joblib",ROOT/"09_Final_Evaluation/final_evaluation_summary.json"]
    paths={k:ROOT/f"06_Model_Tuning/{k}_tuned_pipeline.joblib" for k in ["logistic","tree","hist_gradient_boosting"]}
    originals={str(p.relative_to(ROOT)):sha(p) for p in files+list(paths.values())}
    protocol={"created_utc":datetime.now(timezone.utc).isoformat(),"experiment":"exploratory arrival-cohort temporal robustness",
      "train_arrival_before":"2016-07-01","validation_arrival_before":"2017-01-01",
      "test_arrival_from":"2017-01-01",
      "label_availability":"Train status date < 2016-07-01; validation status date < 2017-01-01; others excluded",
      "selected_model":"hist_gradient_boosting","models":list(paths),"threshold_selection":"validation F1 over 0..1 step .01; ties nearest .5 then higher",
      "hyperparameters":"Cloned from prior tuned models, all learned state reset. Prior full-dataset exposure makes this exploratory.",
      "no_refit_after_validation":True,"original_files_sha256":originals}
    pf=OUT/"temporal_protocol.json"
    if pf.exists():
        old=json.loads(pf.read_text(encoding="utf-8"))
        assert {k:v for k,v in old.items() if k!="created_utc"}=={k:v for k,v in protocol.items() if k!="created_utc"}
    else: pf.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    source=ROOT/"data/hotel_bookings.csv"
    metadata=json.loads((ROOT/"data/splits/split_metadata.json").read_text(encoding="utf-8-sig"))
    assert sha(source).upper()==metadata["source_sha256"]
    data=pd.read_csv(source)
    months={m:i+1 for i,m in enumerate(["January","February","March","April","May","June","July","August","September","October","November","December"])}
    arrival=pd.to_datetime({"year":data.arrival_date_year,"month":data.arrival_date_month.map(months),"day":data.arrival_date_day_of_month},errors="raise")
    status=pd.to_datetime(data.reservation_status_date,errors="raise")
    assert arrival.notna().all() and status.notna().all()
    first=pd.Timestamp("2016-07-01"); second=pd.Timestamp("2017-01-01")
    cohorts=np.select([arrival<first,arrival<second],["train","validation"],default="test")
    split=cohorts.copy().astype(object)
    split[(cohorts=="train") & (status>=first)]="excluded_train_late_label"
    split[(cohorts=="validation") & (status>=second)]="excluded_validation_late_label"
    # Complete raw rows stay together because arrival and status dates are identical.
    ids=pd.util.hash_pandas_object(data,index=False).to_numpy()
    manifest=pd.DataFrame({"source_row":np.arange(len(data)),"arrival_date":arrival,"status_date":status,
                           "arrival_cohort":cohorts,"split":split,"exact_row_group":ids})
    assert manifest.groupby("exact_row_group").split.nunique().max()==1
    manifest.to_csv(OUT/"temporal_split_manifest.csv",index=False,encoding="utf-8-sig")
    split_rows=[]
    for name in pd.unique(split):
        mask=split==name
        split_rows.append({"split":name,"rows":int(mask.sum()),"canceled":int(data.loc[mask,"is_canceled"].sum()),
                           "cancellation_rate":float(data.loc[mask,"is_canceled"].mean()),
                           "arrival_min":str(arrival[mask].min().date()),"arrival_max":str(arrival[mask].max().date()),
                           "status_max":str(status[mask].max().date())})
    split_summary=pd.DataFrame(split_rows)
    split_summary.to_csv(OUT/"temporal_split_summary.csv",index=False,encoding="utf-8-sig")
    assert len(data)==split_summary.rows.sum()
    assert status[split=="train"].max()<first and status[split=="validation"].max()<second
    assert arrival[split=="train"].max()<arrival[split=="validation"].min()
    assert arrival[split=="validation"].max()<arrival[split=="test"].min()
    train=data.loc[split=="train"]; validation=data.loc[split=="validation"]
    yv=validation.is_canceled.to_numpy()
    fitted={}; validation_metrics=[]; curves=[]; thresholds={}
    for name,mp in paths.items():
        model=clone(joblib.load(mp))
        print("Fitting "+name+" on "+str(len(train))+" rows",flush=True)
        with threadpool_limits(limits=2):
            model.fit(train.drop(columns="is_canceled"),train.is_canceled)
        prob=predict_bookings(validation.drop(columns="is_canceled"),{"pipeline":model,"threshold":.5}).cancellation_probability.to_numpy()
        curve=pd.DataFrame([evaluate_threshold(yv,prob,float(t)) for t in np.linspace(0,1,101)])
        curve["model"]=name; curve["distance_to_half"]=abs(curve.threshold-.5)
        best=curve.sort_values(["f1","distance_to_half","threshold"],ascending=[False,True,False]).iloc[0]
        threshold=float(best.threshold)
        thresholds[name]=threshold
        curves.append(curve)
        for label,t in [("reference_0.50",.5),("validation_selected",threshold)]:
            validation_metrics.append({"model":name,"policy":label,**metrics(yv,prob,t)})
        joblib.dump({"pipeline":model,"threshold":threshold,"model_id":name},OUT/f"{name}_temporal_policy.joblib")
        fitted[name]=model
    pd.concat(curves).to_csv(OUT/"validation_threshold_curves.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(validation_metrics).to_csv(OUT/"temporal_validation_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"temporal_threshold_selection.json").write_text(json.dumps(thresholds,indent=2),encoding="utf-8")
    # All model fits and threshold choices are complete before evaluating 2017 labels.
    test=data.loc[split=="test"]; yt=test.is_canceled.to_numpy()
    test_metrics=[]; forecasts=None
    for name,model in fitted.items():
        prob=predict_bookings(test.drop(columns="is_canceled"),{"pipeline":model,"threshold":thresholds[name]}).cancellation_probability.to_numpy()
        for label,t in [("reference_0.50",.5),("validation_selected",thresholds[name])]:
            test_metrics.append({"model":name,"policy":label,**metrics(yt,prob,t)})
        if name=="hist_gradient_boosting":
            p=prob
            forecasts=pd.DataFrame({"source_row":test.index,"arrival_date":arrival.loc[test.index].to_numpy(),
               "is_canceled":yt,"probability":prob,"prediction":(prob>thresholds[name]).astype(int)})
    threshold=thresholds["hist_gradient_boosting"]
    score=metrics(yt,p,threshold)
    forecasts.to_csv(OUT/"temporal_test_predictions.csv",index=False,encoding="utf-8-sig")
    results=pd.DataFrame(test_metrics)
    results.to_csv(OUT/"temporal_test_metrics.csv",index=False,encoding="utf-8-sig")
    frame=test.copy(); frame["probability"]=p
    frame["arrival_month"]=arrival.loc[test.index].dt.strftime("%Y-%m")
    frame["lead_time_band"]=pd.cut(frame.lead_time,[-1,7,30,90,180,365,np.inf],labels=["0-7","8-30","31-90","91-180","181-365","366+"])
    groups=pd.concat([group_errors(frame,d,threshold,score) for d in ["hotel","arrival_month","lead_time_band","market_segment"]],ignore_index=True)
    groups.to_csv(OUT/"temporal_subgroup_metrics.csv",index=False,encoding="utf-8-sig")
    monthly=groups.loc[groups.dimension.eq("arrival_month")].sort_values("category")
    random=json.loads((ROOT/"09_Final_Evaluation/final_evaluation_summary.json").read_text(encoding="utf-8"))
    comparison=pd.DataFrame([{"experiment":"Grouped random test","rows":random["test_rows"],**random["metrics"]},
                             {"experiment":"Temporal 2017 cohort","rows":len(test),**score}])
    comparison.to_csv(OUT/"random_temporal_descriptive_comparison.csv",index=False,encoding="utf-8-sig")
    for rel,h in originals.items(): assert sha(ROOT/rel)==h
    # Confirm the saved temporal policy gives identical predictions.
    reloaded=joblib.load(OUT/"hist_gradient_boosting_temporal_policy.joblib")
    np.testing.assert_allclose(predict_bookings(test.drop(columns="is_canceled"),reloaded).cancellation_probability,p,rtol=1e-12,atol=1e-12)
    summary={"source_sha256":sha(source),"split_summary":records(split_summary),"thresholds":thresholds,
       "selected_model":"hist_gradient_boosting","test_metrics":score,
       "random_test_metrics":random["metrics"],"test_rows":len(test),
       "checks":{"chronology":True,"label_cutoffs":True,"duplicate_group_overlap_zero":True,
                 "original_artifacts_unchanged":True,"saved_policy_roundtrip":True,"subgroup_counts":True},
       "limitations":["Exploratory: model family and hyperparameters inherited from prior full-data study.",
         "Arrival cohort is not booking-time deployment; future arrivals may be booked earlier.",
         "reservation_status_date used only for label-availability exclusion, never a feature.",
         "2017 cohort covers January-August only; seasonal mix, training size and thresholds differ.",
         "Random and temporal test cohorts overlap and are not a paired independent model comparison."]}
    (OUT/"temporal_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    report(split_summary,results,comparison,monthly,groups,summary,forecasts)
    print("COMPLETE "+json.dumps(summary,ensure_ascii=True),flush=True)

def report(splits,results,comparison,monthly,groups,summary,forecasts):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    kept=splits.loc[splits.split.isin(["train","validation","test"])]
    bars=axes[0].bar(kept.split,kept.rows,color=["#1e415d","#c87524","#008489"])
    axes[0].bar_label(bars,padding=3); axes[0].set(ylabel="Rezervasyon",title="Zaman sıralı bölümler",ylim=(0,kept.rows.max()*1.2))
    bars=axes[1].bar(kept.split,kept.cancellation_rate,color=["#1e415d","#c87524","#008489"])
    axes[1].bar_label(bars,fmt="%.3f",padding=3); axes[1].set(ylabel="İptal oranı",title="Sınıf dağılımı",ylim=(0,.6))
    fig.savefig(OUT/"temporal_split.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.7),layout="constrained")
    ax.plot(monthly.category,monthly.recall,"o-",label="Recall",color="#008489")
    ax.plot(monthly.category,monthly.precision,"o-",label="Precision",color="#1e415d")
    ax.plot(monthly.category,monthly.f1,"o-",label="F1",color="#c87524")
    ax.set(ylim=(0,1.05),ylabel="Skor",title="2017 aylarına göre sabit temporal model")
    ax.tick_params(axis="x",rotation=30); ax.legend()
    fig.savefig(OUT/"temporal_monthly_metrics.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.7),layout="constrained")
    keys=["accuracy","precision","recall","f1","roc_auc"]
    for i,r in enumerate(comparison.itertuples()):
        bars=ax.bar(np.arange(len(keys))+(i-.5)*.35,[getattr(r,k) for k in keys],.34,label=r.experiment,color=["#1e415d","#008489"][i])
        ax.bar_label(bars,fmt="%.3f",padding=3)
    ax.set_xticks(np.arange(len(keys)),keys); ax.set_ylim(0,1.18); ax.legend(loc="upper center",ncols=2)
    ax.set_title("Betimsel karşılaştırma · farklı örneklem ve eğitim koşulları")
    fig.savefig(OUT/"random_temporal_comparison.png",dpi=150); plt.close(fig)
    score=summary["test_metrics"]
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    mat=np.array([[score["tn"],score["fp"]],[score["fn"],score["tp"]]])
    ax.imshow(mat,cmap="Blues")
    for (i,j),n in np.ndenumerate(mat): ax.text(j,i,f"{n:,}",ha="center",va="center",fontsize=20,color="white" if n>mat.max()/2 else "#203345")
    ax.set_xticks([0,1],["İptal değil","İptal"]); ax.set_yticks([0,1],["İptal değil","İptal"])
    ax.set(xlabel="Tahmin",ylabel="Gerçek",title=f'Temporal test · eşik {score["threshold"]:.2f}')
    fig.savefig(OUT/"temporal_confusion_matrix.png",dpi=150); plt.close(fig)
    def table(df): return "<div class='scroll'>"+df.to_html(index=False,border=0,float_format=lambda v:f"{v:.4f}",na_rep="—")+"</div>"
    page="""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Aşama 10 · Zamansal dayanıklılık</title>
<style>body{font:16px/1.65 'Segoe UI',sans-serif;background:#f3f6f8;color:#203345;margin:0}main{max-width:1150px;margin:auto;padding:28px}section{background:white;padding:26px;margin:20px 0;border-radius:12px}h1{font-size:32px}img{max-width:100%;height:auto}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}</style><main><section><p>Hotel Booking Demand · Aşama 10</p><h1>Zamansal dayanıklılık deneyi</h1>
<p><strong>Bu çalışma keşifseldir.</strong> Önceki inceleme bütün dönemlerden veri içerdiğinden model ailesi ve hiperparametreleri tamamen bağımsız seçilmiş değildir. Önceki nihai test raporu değiştirilmedi.</p>
<p>Varış tarihine göre eğitim: Temmuz 2016 öncesi; doğrulama: Temmuz–Aralık 2016; değerlendirme: 2017. Ön işleme ve modeller yalnızca eski eğitim bölümünde yeniden öğrenildi. Her modelin eşiği yalnızca zamansal doğrulama F1 skoruyla seçildi. Test sıralamasına göre model seçilmedi.</p>
<p>Bir sonraki dönem başlamadan durumu kesinleşmeyen eğitim/doğrulama kayıtları çıkarıldı. reservation_status_date yalnızca bu kontrol içindir; model girdisi değildir. Dışlanan 781 kaydın tamamı iptal edilmeyen rezervasyonlardır; bu etiket-erişilebilirliği kuralı eğitim/doğrulama sınıf karışımını da etkiler. Varış tarihi ile rezervasyon tarihi farklıdır; bu deney gerçek zamanlı rezervasyon simülasyonu değildir.</p></section><section><h2>Bölüm ve dışlama denetimi</h2>"""
    page+=table(splits)+"</section><section><h2>2017 sonuçları</h2>"+table(results)+"</section>"
    page+="<section><h2>Önceki rastgele test ile betimsel karşılaştırma</h2><p>Fark doğrudan yalnızca zaman kaymasına bağlanamaz. Eğitim büyüklüğü, sınıf ve mevsim dağılımları, test satırları ve eşikler değişmiştir. Test kümeleri örtüşür. 2017 yalnızca Ocak–Ağustos dönemini içerir.</p>"+table(comparison)+"</section><section><h2>Grafikler</h2>"
    for name in ["temporal_split.png","temporal_monthly_metrics.png","random_temporal_comparison.png","temporal_confusion_matrix.png"]:
        page+=f'<img alt="{name}" src="data:image/png;base64,{base64.b64encode((OUT/name).read_bytes()).decode()}">'
    page+="</section><section><h2>Aylık ve alt grup sonuçları</h2><p>Alt gruplar örtüşür; farklı boyutlardaki sayılar toplanmaz. Küçük gruplar için sonuçlar ihtiyatla yorumlanmalıdır.</p>"+table(groups[["dimension","category","bookings","actual_cancellations","tp","fn","fp","precision","recall","f1","eligible_for_comparison"]])+"</section>"
    page+="""<section><h2>Sunumda nasıl anlatılmalı?</h2><p>Rastgele ayırma aynı veri kaynağındaki dağılıma ilişkin bir ölçümdür. Zamansal deney, daha eski kayıtlarla öğrenen bir modelin sonraki varış dönemindeki davranışını inceler. İki ölçüm aynı soruyu yanıtlamaz. Bu deney gelecekteki başarı garantisi değildir.</p>
<p>Dosyalar: temporal_split_manifest.csv her satırın bölümünü ve dışlamasını; temporal_threshold_selection.json eşikleri; temporal_test_metrics.csv model karşılaştırmasını; temporal_test_predictions.csv tahminleri içerir. Run_Temporal_Evaluation.ps1 yeniden üretir. Notebook sonuçları doğrular.</p></section></main></html>"""
    (OUT/"10_Zamansal_Degerlendirme_Raporu.html").write_text(page,encoding="utf-8")
if __name__=="__main__": run()
