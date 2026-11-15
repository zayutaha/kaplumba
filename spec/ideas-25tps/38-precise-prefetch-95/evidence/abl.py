import sys
exec(open('bake2.py').read().split("m=HistGradientBoostingClassifier")[0])
from sklearn.linear_model import LogisticRegression
Xte=np.vstack([f for _,_,f,_ in sub['te']]); Yte=np.concatenate([y for *_,y in sub['te']])
ncyc=len({r['ci'] for r,*_ in sub['te']}); totT=sum(len(r['T']) for r,*_ in sub['te'])
names=['mx','sm','rk','j','nrow','b','cw','mx0','smtop','inprev','ncand']
def recall_at(P, n=157):
    th=np.sort(P)[::-1][int(n*ncyc)]; sel=P>=th; tp=(Yte&sel).sum(); return tp/sel.sum(), tp/totT
def fit(cols,kind='gbm'):
    m=HistGradientBoostingClassifier(max_iter=150,max_depth=5) if kind=='gbm' else LogisticRegression(max_iter=500)
    X=Xtr[:,cols]; 
    if kind!='gbm':
        mu=X.mean(0); sd=X.std(0)+1e-6; m.fit((X-mu)/sd,ytr); return recall_at(m.predict_proba((Xte[:,cols]-mu)/sd)[:,1])
    m.fit(X,ytr); return recall_at(m.predict_proba(Xte[:,cols])[:,1])
allc=list(range(11))
print('all gbm',fit(allc))
for i in allc: print('drop',names[i],fit([c for c in allc if c!=i]))
print('only mx,j',fit([0,3])); print('mx,sm,rk,j',fit([0,1,2,3]))
print('logreg all',fit(allc,'lr'))
