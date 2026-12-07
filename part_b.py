"""Churn modelling with point-in-time features, leakage audit, CV and cost threshold."""
from pathlib import Path
import json
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from features import build_features,NUMERIC,CATEGORICAL,FEATURES
ROOT=Path(__file__).parent; OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)

def make_preprocessor():
    """Create train-fitted numeric and categorical preprocessing."""
    return ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),CATEGORICAL)])

def cost(y,p,t):
    """Compute business cost for threshold t."""
    pred=(p>=t).astype(int); fn=int(((y==1)&(pred==0)).sum()); fp=int(((y==0)&(pred==1)).sum()); return 1200*fn+300*fp

def main():
    """Train, validate, select a cost threshold, evaluate once on test, and persist artifacts."""
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv'); d=build_features(s,r)
    y=d.churned.astype(int); X=d[FEATURES]
    Xr,Xte,yr,yte,idxr,idxte=train_test_split(X,y,d.index,test_size=.2,stratify=y,random_state=42)
    Xtr,Xv,ytr,yv,idxtr,idxv=train_test_split(Xr,yr,idxr,test_size=.25,stratify=yr,random_state=42)
    prep=make_preprocessor(); prep.fit(Xtr)
    Xt=prep.transform(Xtr); assert not np.isnan(Xt.toarray() if hasattr(Xt,'toarray') else Xt).any()
    print('split',len(Xtr),len(Xv),len(Xte),'churners',int(ytr.sum()),int(yv.sum()),int(yte.sum()),'features',Xt.shape[1])
    print('age_median',prep.named_transformers_['num'].named_steps['impute'].statistics_[1],'tenure_mean',prep.named_transformers_['num'].named_steps['scale'].mean_[0], 'full',X.tenure_months.mean())
    # leakage experiment
    leak_num=NUMERIC+['next_cycle_recharge_inr']; leak_cat=CATEGORICAL+['closure_request_logged']
    def pp(n,c): return ColumnTransformer([('num',Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]),n),('cat',Pipeline([('i',SimpleImputer(strategy='most_frequent')),('o',OneHotEncoder(handle_unknown='ignore'))]),c)])
    dl=d.copy(); XL=dl[FEATURES+['closure_request_logged','next_cycle_recharge_inr']]
    for tag,xx,nn,cc in [('leaky',XL,leak_num,leak_cat),('clean',X,NUMERIC,CATEGORICAL)]:
        m=Pipeline([('prep',pp(nn,cc)),('model',RandomForestClassifier(n_estimators=100,random_state=42))]); m.fit(xx.loc[idxtr],ytr); pv=m.predict(xx.loc[idxv]); print('leakage',tag,accuracy_score(yv,pv),f1_score(yv,pv))
    # validation baselines
    for model in [LogisticRegression(max_iter=1000),DecisionTreeClassifier(random_state=42),RandomForestClassifier(n_estimators=100,random_state=42)]:
        m=Pipeline([('prep',make_preprocessor()),('model',model)]); m.fit(Xtr,ytr); pred=m.predict(Xv); print('baseline',type(model).__name__,'train_acc',m.score(Xtr,ytr),'val',accuracy_score(yv,pred),f1_score(yv,pred))
    depth_rows=[]
    for depth in range(1,11):
        dm=Pipeline([('prep',make_preprocessor()),('model',DecisionTreeClassifier(max_depth=depth,random_state=42))]).fit(Xtr,ytr)
        depth_rows.append({'max_depth':depth,'train_accuracy':dm.score(Xtr,ytr),'validation_f1':f1_score(yv,dm.predict(Xv))})
    pd.DataFrame(depth_rows).to_csv(OUT/'tree_depth_sweep.csv',index=False)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    log=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=1000))]),{'model__C':[.01,.1,1,10,100]},cv=cv,scoring='f1',return_train_score=False).fit(Xtr,ytr)
    rf=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(random_state=42))]),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]},cv=cv,scoring='f1',return_train_score=False,n_jobs=-1).fit(Xtr,ytr)
    results={}
    for name,gs in [('logistic',log),('forest',rf)]:
        i=gs.best_index_; p=gs.predict_proba(Xv)[:,1]; thresholds=np.round(np.arange(.1,.901,.05),2); costs=[cost(yv.to_numpy(),p,t) for t in thresholds]; best_t=float(thresholds[int(np.argmin(costs))]); pt=gs.predict_proba(Xte)[:,1]; pred=(pt>=best_t).astype(int); tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
        results[name]={'best_params':gs.best_params_,'cv_f1':gs.best_score_,'cv_std':gs.cv_results_['std_test_score'][i],'threshold':best_t,'validation_cost':min(costs),'test_confusion':[int(tn),int(fp),int(fn),int(tp)],'test_precision':precision_score(yte,pred,zero_division=0),'test_recall':recall_score(yte,pred,zero_division=0),'test_f1':f1_score(yte,pred,zero_division=0),'test_cost':cost(yte.to_numpy(),pt,best_t)}
    chosen='forest' if results['forest']['validation_cost']<=results['logistic']['validation_cost'] else 'logistic'; model=rf.best_estimator_ if chosen=='forest' else log.best_estimator_; threshold=results[chosen]['threshold']
    joblib.dump({'pipeline':model,'threshold':threshold,'feature_columns':FEATURES,'model_name':chosen},OUT/'churn_model.joblib')
    loaded=joblib.load(OUT/'churn_model.joblib')['pipeline']; assert np.array_equal(model.predict_proba(Xte),loaded.predict_proba(Xte))
    # Explainability artifacts from tuned estimators, using transformed feature names.
    rfpipe=rf.best_estimator_; rfprep=rfpipe.named_steps['prep']; rfest=rfpipe.named_steps['model']; names=rfprep.get_feature_names_out()
    imp=pd.DataFrame({'feature':names,'importance':rfest.feature_importances_}).sort_values('importance',ascending=False).head(10)
    imp.to_csv(OUT/'rf_feature_importance.csv',index=False)
    logpipe=log.best_estimator_; lognames=logpipe.named_steps['prep'].get_feature_names_out(); coef=logpipe.named_steps['model'].coef_[0]
    pd.DataFrame({'feature':lognames,'coefficient':coef}).to_csv(OUT/'logistic_coefficients.csv',index=False)
    probs=model.predict_proba(Xte)[:,1]; pd.DataFrame({'subscriber_id':d.loc[idxte,'subscriber_id'].values,'churn_probability':probs,'churned':yte.values}).to_csv(OUT/'test_scores.csv',index=False)
    (OUT/'part_b_metrics.json').write_text(json.dumps({'models':results,'selected':chosen,'threshold':threshold},indent=2))
    print(json.dumps({'models':results,'selected':chosen},indent=2))
if __name__=='__main__': main()
