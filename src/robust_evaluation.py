"""Repeated record-wise vs subject-wise CV (fixed settings, balanced class weights).
Run from the project root: python src/robust_evaluation.py"""
import pandas as pd, numpy as np, warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=[]
warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score as ba, roc_auc_score as auc, accuracy_score as acc, recall_score as rec
d=pd.read_csv('data/raw/parkinsons.csv')
d['sid']=d.name.str.extract(r'(S\d+)')
print(d.shape, d.sid.nunique(), 'missing',d.isna().sum().sum(), 'dups',d.drop(columns='name').duplicated().sum())
g=d.groupby('sid').status.agg(['first','nunique','size']); print(g['first'].value_counts().to_dict(), 'mixed',(g['nunique']>1).sum(), g['size'].value_counts().to_dict()); print(sorted(g.index))
X=d.drop(columns=['name','status','sid']); y=d.status.values; G=d.sid.values
C=X.corr().abs().values; print('pairs r>0.9:',(np.triu(C,1)>0.9).sum())
models={'LogReg':lambda:LogisticRegression(C=0.1,max_iter=5000,class_weight='balanced'),
 'SVM-linear':lambda:SVC(kernel='linear',C=0.1,class_weight='balanced'),
 'SVM-rbf':lambda:SVC(class_weight='balanced'),
 'RF':lambda:RandomForestClassifier(200,random_state=0,class_weight='balanced'),
 'KNN':lambda:KNeighborsClassifier(5)}
for name,f in models.items():
  for mode in ['random','subject']:
    R=[]
    for seed in range(20):
      cv=(StratifiedKFold if mode=='random' else StratifiedGroupKFold)(5,shuffle=True,random_state=seed)
      p=np.zeros(len(y));s=np.zeros(len(y))
      for tr,te in cv.split(X,y,G if mode=='subject' else None):
        m=make_pipeline(StandardScaler(),f()).fit(X.iloc[tr],y[tr]); p[te]=m.predict(X.iloc[te])
        s[te]=m.decision_function(X.iloc[te]) if hasattr(m,'decision_function') else m.predict_proba(X.iloc[te])[:,1]
      R.append([acc(y,p),ba(y,p),auc(y,s),rec(y,p),rec(y,p,pos_label=0)])
    R=np.array(R);rows.append((name,mode,R[:,2].mean()));print(f'{name:11s}{mode:8s} acc {R[:,0].mean():.3f} bal {R[:,1].mean():.3f}±{R[:,1].std():.3f} auc {R[:,2].mean():.3f}±{R[:,2].std():.3f} sens {R[:,3].mean():.3f} spec {R[:,4].mean():.3f}')

t=pd.DataFrame(rows,columns=['model','mode','auc']).pivot(index='model',columns='mode',values='auc')[['random','subject']]
t=t.sort_values('subject',ascending=False)
t.columns=['Random split (leaky)','Subject-wise split']
ax=t.plot.bar(figsize=(10,6),rot=0,ylim=(0,1.15),color=['#C94C4C','#1F7A8C'])
for bars in ax.containers: ax.bar_label(bars,fmt='%.2f')
ax.axhline(0.5,color='gray',ls='--',lw=1)
ax.set_xlabel(''); ax.set_ylabel('ROC-AUC (dashed line = chance)'); ax.legend(loc='upper right')
ax.set_title('Effect of data leakage on measured performance')
plt.tight_layout(); plt.savefig('figures/leakage_comparison.png',dpi=300)
print('Saved figures/leakage_comparison.png')
