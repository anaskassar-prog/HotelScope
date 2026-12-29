"""Kayıt sözlüğü ve eğitim kısmına dayalı EDA."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiment import ROOT, OUT, FIELDS, raw, saved, BookingFeatures
from preprocessing import EXCLUDED, CATEGORICAL, DERIVED
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
FIG=ROOT/'figures'
INK='#183952'
TEAL='#087970'
RED='#B34332'
GOLD='#DB9B27'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.titleweight':'bold','axes.titlecolor':INK,'axes.labelcolor':INK,'axes.edgecolor':'#9FADB3',
    'xtick.color':INK,'ytick.color':INK,'figure.facecolor':'white','font.family':'DejaVu Sans'})
def finish(fig,name):
    fig.tight_layout(pad=1.3)
    fig.savefig(FIG/(name+'.png'),dpi=170,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
def eda():
    FIG.mkdir(exist_ok=True)
    df=raw()
    sp=pd.read_csv(OUT/'split.csv')
    tr=df.loc[sp.fold>=0].copy()
    assert len(tr)==95537 and set(sp.fold)=={-1,0,1,2}
    src=pd.read_csv(ROOT/'data'/'fields.csv')
    info=[]
    for _,r in src.iterrows():
        c=r.Alan
        a=df[c]
        typ='Kategorik' if c in CATEGORICAL+['assigned_room_type','deposit_type','company','reservation_status'] else 'Sayısal'
        if c in ['is_repeated_guest','is_canceled']:typ='İkili'
        if c=='reservation_status_date':typ='Tarih'
        if c=='arrival_date_month':typ='Sıralı'
        unit={'lead_time':'gün','arrival_date_year':'yıl','arrival_date_month':'ay',
             'arrival_date_week_number':'hafta','arrival_date_day_of_month':'gün','days_in_waiting_list':'gün',
             'reservation_status_date':'YYYY-AA-GG','adr':'gecelik fiyat (para birimi belirtilmemiş)',
             'stays_in_weekend_nights':'gece','stays_in_week_nights':'gece','adults':'kişi',
             'children':'kişi','babies':'kişi','is_canceled':'0 iptal değil / 1 iptal',
             'is_repeated_guest':'0 hayır / 1 evet'}.get(c,'adet')
        if typ in ['Kategorik','Sıralı']:
            unit=', '.join(map(str,sorted(a.dropna().unique()))) if a.nunique()<=14 else str(a.nunique())+' ayrı kod (kategori_listesi.csv)'
        role='Hedef' if c=='is_canceled' else 'Öznitelik' if c in FIELDS else 'Dışarıda'
        info.append([c,r.Aciklama,typ,unit,int(a.isna().sum()),round(a.isna().mean()*100,5),
            round(tr[c].isna().mean()*100,5),role,EXCLUDED.get(c,'')])
    d=pd.DataFrame(info,columns=['Alan','Açıklama','Tür','Birim veya kategoriler','Eksik sayı','Eksik %','Eğitim eksik %','Rol','Gerekçe'])
    d.to_csv(ROOT/'data'/'veri_sozlugu.csv',index=False,encoding='utf-8-sig')
    cat=[(c,v) for c in ['agent','company','country'] for v in sorted(df[c].dropna().unique())]
    pd.DataFrame(cat,columns=['Alan','Kategori']).to_csv(ROOT/'data'/'kategori_listesi.csv',index=False,encoding='utf-8-sig')
    z=BookingFeatures().transform(tr)
    z['is_canceled']=tr.is_canceled
    corr=z.select_dtypes('number').corr(method='spearman')
    corr.to_csv(OUT/'spearman.csv')
    count=tr.is_canceled.value_counts().sort_index()
    rates=tr.groupby(pd.cut(tr.lead_time,[-1,7,30,90,365,np.inf],labels=['0–7','8–30','31–90','91–365','366+']),observed=True).is_canceled.agg(['size','mean'])
    rates.to_csv(OUT/'lead_rates.csv')
    gaps=tr.isna().mean().mul(100).sort_values(ascending=False).head(4)
    summary={'rows':len(df),'columns':len(df.columns),'positive':int(df.is_canceled.sum()),
      'train':len(tr),'train_cancel':int(tr.is_canceled.sum()),'holdout':len(df)-len(tr),
      'groups':int(sp.group_id.nunique()),'overlap':int(sp.groupby('group_id').fold.nunique().gt(1).sum()),
      'duplicates':int(tr.duplicated().sum()),'empty_rooms':int(z.zero_guests.sum()),'zero_nights':int(z.zero_nights.sum()),
      'lead_q99':float(tr.lead_time.quantile(.99)),'lead_max':int(tr.lead_time.max()),'adr_min':float(tr.adr.min()),'adr_max':float(tr.adr.max()),
      'missing':tr.isna().sum().loc[lambda s:s>0].to_dict(),'counts':sp.groupby('fold').size().to_dict(),
      'train_types':tr.groupby('hotel').is_canceled.mean().to_dict(),
      'lead_corr':float(corr.loc['lead_time','is_canceled']),'nights_corr':float(corr.loc['total_nights','stays_in_week_nights']),
      'guests_corr':float(corr.loc['total_guests','adults'])}
    assert summary['overlap']==0 and d.shape[0]==32
    saved(summary,OUT/'summary.json')
    fig,ax=plt.subplots(1,2,figsize=(10.4,3.35))
    b=ax[0].bar(['İptal edilmedi','İptal edildi'],count,color=[INK,TEAL],width=.58)
    ax[0].bar_label(b,labels=[f'{v:,}  (%{100*v/len(tr):.1f})'.replace(',',' ') for v in count],padding=4)
    ax[0].set(title='Eğitimde sınıf dengesi',ylabel='Rezervasyon sayısı',xlabel='Rezervasyon sonucu',ylim=(0,count.max()*1.2))
    a=ax[1]; b=a.barh(gaps.index[::-1],gaps.values[::-1],color=[TEAL,TEAL,TEAL,RED],height=.62)
    a.bar_label(b,labels=[f'%{v:.3f}' for v in gaps.values[::-1]],padding=3)
    a.set(title='Eksik değerlerin payı',xlabel='Eğitim kayıtları içindeki pay (%)',xlim=(0,119))
    finish(fig,'balance')
    fig,ax=plt.subplots(1,2,figsize=(10.4,3.4))
    ax[0].hist(tr.lead_time,bins=np.arange(0,781,30),color=INK,edgecolor='white')
    ax[0].set(title='Rezervasyondan varışa süre',xlabel='Bekleme süresi (gün)',ylabel='Rezervasyon sayısı')
    a=ax[1]; b=a.bar(rates.index.astype(str),rates['mean']*100,color=[TEAL]*4+[GOLD],width=.67)
    a.bar_label(b,fmt='%.1f',padding=3)
    a.set(title='Süreye göre iptal oranı',xlabel='Varışa kalan gün',ylabel='İptal oranı (%)',ylim=(0,85))
    finish(fig,'lead')
    cols=['lead_time','previous_cancellations','stays_in_week_nights','total_nights','adults','total_guests','is_canceled']
    labs=['Süre','Önceki iptal','Hafta içi gece','Toplam gece','Yetişkin','Misafir','İptal']
    fig,a=plt.subplots(figsize=(8.2,4.25))
    mat=corr.loc[cols,cols].values
    a.imshow(mat,cmap='BrBG',vmin=-1,vmax=1,aspect='auto')
    a.set_xticks(range(len(cols)),labs,fontsize=9);a.set_yticks(range(len(cols)),labs)
    a.set_title('Eğitim verisinde Spearman korelasyonu (ρ)',pad=12)
    for (i,j),v in np.ndenumerate(mat):
        a.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.57 else INK)
    finish(fig,'correlation')
    print(summary)
if __name__=='__main__':eda()
