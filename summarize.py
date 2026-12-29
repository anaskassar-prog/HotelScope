"""Karşılaştırma tablosu ve görseller, yalnız kayıtlı deneylerden."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiment import OUT, ROUTES, METRICS, PEOPLE, read_grid, saved
from explore import plt, finish, INK, TEAL, RED, GOLD
import numpy as np
import pandas as pd
import json,itertools

def summaries():
    lock=json.loads((OUT/'frozen.json').read_text(encoding='utf-8'))
    k=lock['selected']
    test=pd.read_csv(OUT/'test.csv').set_index('route')
    g=read_grid().query('best_in_family').copy()
    g['üye']=g.route.map(PEOPLE)
    g['gap']=g.train_F1-g.F1_mean
    for m in METRICS:g['test_'+m]=g.route.map(test[m]).where(g.finalist)
    g.to_csv(OUT/'team.csv',index=False,encoding='utf-8-sig')
    w=g.query('finalist').set_index('route').loc[ROUTES]
    fstats=[]
    cols={}
    for r in ROUTES:
        f=pd.read_csv(OUT/(r+'_features.csv'),dtype={'fold':str})
        sets=[set(f.loc[f.fold==str(j),'feature']) for j in range(3)]
        cols[r]=set(f.loc[f.fold=='refit','feature'])
        fstats.append(dict(route=r,n=len(cols[r]),stable=len(set.intersection(*sets)),
             Jaccard=np.mean([len(a&b)/len(a|b) for a,b in itertools.combinations(sets,2)]),
             seconds=lock['locks'][r]['seconds'], refit_s=lock['locks'][r]['refit_s']))
    pd.DataFrame(fstats).to_csv(OUT/'stability.csv',index=False)
    assert len(set(map(frozenset,cols.values())))==4
    assert (test[['TP','FP','TN','FN']].sum(axis=1)==23853).all()
    assert np.allclose(test.F1,2*test.TP/(2*test.TP+test.FP+test.FN))
    assert g.groupby('route').size().eq(5).all()
    fig,a=plt.subplots(figsize=(9.8,3.25))
    for i,(r,p) in enumerate(w.iterrows()):
        c=TEAL if r==k else INK
        a.errorbar(p.F1_mean,i,xerr=p.F1_std,fmt='o',capsize=6,color=c,lw=2.5,ms=9)
        a.text(p.F1_mean+p.F1_std+.0012,i,f'{p.F1_mean:.4f}',va='center',fontsize=10,color=c,weight='bold')
    a.set_yticks(range(4),[f'{r} · {int(w.loc[r,"n"])} sütun · {w.loc[r,"model"]}' for r in ROUTES])
    a.set(xlim=((w.F1_mean-w.F1_std).min()-.003,(w.F1_mean+w.F1_std).max()+.009),ylim=(-.6,3.6),
          title='Her yolun en iyi modeli aynı üç katta karşılaştırıldı',xlabel='İptal F1 puanı (ortalama ± 1 standart sapma)')
    a.invert_yaxis();a.grid(axis='x',alpha=.2)
    finish(fig,'tradeoff')
    z=test.loc[k]
    fig,ax=plt.subplots(1,2,figsize=(10.3,3.6),gridspec_kw={'width_ratios':[1,1.55]})
    a=ax[0]
    mat=np.array([[z.TN,z.FP],[z.FN,z.TP]],int)
    a.imshow([[0,1],[1,0]],cmap=matplotlib_colors(),aspect='auto')
    for (i,j),v in np.ndenumerate(mat):
        a.text(j,i,f'{v:,}'.replace(',','.'),ha='center',va='center',fontsize=16,weight='bold',color=INK)
    a.set_xticks([0,1],['Diğer','İptal']);a.set_yticks([0,1],['Diğer','İptal'])
    a.set(title='Testte rezervasyon sayısı',xlabel='Tahmin',ylabel='Gerçek sonuç')
    groups=pd.read_csv(OUT/'groups.csv')
    sub=groups[(groups.route==k)&(groups.field=='lead_time')].set_index('group').loc[['0–7','8–30','31–90','91–365','366+']]
    a=ax[1];b=a.bar(sub.index,sub.recall*100,color=[RED]+[TEAL]*4,width=.66)
    a.bar_label(b,fmt='%.1f',padding=3)
    a.set(title='Varışa kalan süreye göre duyarlılık',ylim=(0,110),xlabel='Süre (gün)',ylabel='Yakalanan iptal (%)')
    finish(fig,'mistakes')
    imp=pd.read_csv(OUT/'importance.csv').head(7).iloc[::-1]
    fig,a=plt.subplots(figsize=(9.6,3.55))
    a.barh(imp.field,imp['mean'],xerr=imp.sd,capsize=3,color=[INK]*4+[TEAL]*3,height=.67)
    a.set(title='Hangi bilgi karıştırıldığında model en çok zorlanıyor?',xlabel='Doğrulama F1 puanındaki düşüş (5 tekrar, ortalama ± ss)')
    a.grid(axis='x',alpha=.15);finish(fig,'importance')
    print(w[['model','n','F1_mean','F1_std','test_F1']])
def matplotlib_colors():
    from matplotlib.colors import ListedColormap
    return ListedColormap(['#CCEAE3','#F6D9CC'])
if __name__=='__main__':summaries()
