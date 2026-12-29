"""Sonuçları Türkçe, okunabilir HTML tablolarına çevirir. Model seçimi yapmaz."""
from html import escape
import json
from IPython.display import display, HTML, Image
import numpy as np
import pandas as pd
from experiment import ROOT,OUT,METRICS,ROUTES,PEOPLE,read_grid
LABELS={'Dummy':'Çoğunluk','Logistic':'Lojistik','Tree':'Karar ağacı','RF':'Rastgele orman','HGB':'HistGradientBoosting'}
def fmt(val,n=3):
    return f'{val:.{n}f}'.replace('.',',')
def show(head,rows,best=(),caption=''):
    s='<div style="overflow-x:auto"><table style="border-collapse:collapse;font:13px/1.45 Arial,sans-serif;color:#12334b;text-align:left;width:100%">'
    if caption:s+='<caption style="text-align:left;font-weight:bold;padding:8px 0;color:#087970">'+escape(caption)+'</caption>'
    s+='<thead><tr>'+''.join('<th style="padding:9px 7px;background-color:#183952;color:white;text-align:left">'+escape(str(h))+'</th>' for h in head)+'</tr></thead><tbody>'
    for i,row in enumerate(rows):
        s+='<tr>'
        for j,cell in enumerate(row):
            mark=(i,j) in best
            bg='#CCEFE7' if mark else ('#F0F4F6' if i%2 else '#FFFFFF')
            val=escape(str(cell))
            if mark: val='<strong>★ '+val+'</strong>'
            s+=f'<td style="background:{bg};color:#16364f;padding:8px 7px;border-bottom:1px solid #cfdae0;text-align:left">{val}</td>'
        s+='</tr>'
    display(HTML(s+'</tbody></table></div>'))
def plot(name,width=850):
    display(Image(filename=str(ROOT/'figures'/(name+'.png')),width=width))
def cv(r,m):
    return fmt(r[m+'_mean'])+' ± '+fmt(r[m+'_std'])
def team():
    g=read_grid().query('finalist').reset_index(drop=True)
    test=pd.read_csv(OUT/'test.csv').set_index('route')
    rows=[]
    for _,r in g.iterrows():
        rows.append([PEOPLE[r.route],r.route+' ('+str(r.n)+')',LABELS[r.model]]+
          [cv(r,m)+' / '+fmt(test.loc[r.route,m]) for m in METRICS])
    show(['Üye','Seçim (n)','Model']+[m+' · ÇD / test' for m in METRICS],rows,
        [(int(g[m+'_mean'].idxmax()),j+3) for j,m in enumerate(METRICS)],'Her yolun eğitimde seçilen finalisti • yıldız en yüksek ÇD ortalamasını gösterir')
def comparison(grid,route):
    t=pd.read_csv(OUT/'test.csv').set_index('route').loc[route]
    g=grid.loc[grid.best_in_family].reset_index(drop=True)
    rows=[]
    for i,r in g.iterrows():
        rows.append([LABELS[r.model],route+' ('+str(r.n)+')']+[cv(r,m) for m in METRICS]+
          [' / '.join(fmt(t[m]) for m in METRICS) if r.finalist else '—',fmt(r.train_F1),fmt(r.fit_s,2)])
    show(['Model','Küme (n)','F1','Kesinlik','Duyarlılık','ROC AUC','Test¹','Eğitim F1','Süre (sn)'],rows,
        [(int(g[m+'_mean'].idxmax()),j+2) for j,m in enumerate(METRICS)],'ÇD ortalaması ± ss • ★ en yüksek ortalama • ¹ yalnız finalist, aynı dört ölçüt sırasıyla')
    win=g.loc[g.finalist].iloc[0]
    base=g.loc[g.model=='Dummy'].iloc[0]
    other=g.loc[~g.finalist].sort_values('F1_mean',ascending=False).iloc[0]
    gap=win.train_F1-win.F1_mean
    risk='Bu fark, yeni kayıtlarda performans düşüşü riski olduğunu gösterir.' if gap>.04 else 'Bu fark sınırlı görünse de dönem değişimini dışlamaz.'
    margin=win.F1_mean-other.F1_mean
    difference=fmt(margin,8 if 0<margin<0.0001 else 4)
    display(HTML('<p style="line-height:1.6">'+LABELS[win.model]+' çoğunluk tahminine göre ÇD F1 değerini '+fmt(win.F1_mean-base.F1_mean)+' puan artırdı. İkinci sıradaki '+LABELS[other.model]+' ile fark '+difference+' puandır ve tek başına istatistiksel üstünlük kanıtı değildir. Eğitim F1 ile ÇD F1 arasındaki fark '+fmt(gap)+' puandır. '+risk+'</p>'))

