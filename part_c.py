"""Subscriber clustering, next-cycle spend regression and revenue-at-risk ranking."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,r2_score,mean_absolute_error,mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
ROOT=Path(__file__).parent; OUT=ROOT/'outputs'

def main():
    """Run clustering, profile segments, regression and rank test subscribers."""
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); scores=pd.read_csv(OUT/'test_scores.csv')
    cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; scaler=StandardScaler(); Z=scaler.fit_transform(s[cols])
    kmrows=[]; models={}
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(Z); models[k]=km; kmrows.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(Z,km.labels_)})
    pd.DataFrame(kmrows).to_csv(OUT/'kmeans_scores.csv',index=False)
    k=4; km=models[k]; s['segment_id']=km.labels_
    prof=s.groupby('segment_id').agg(size=('subscriber_id','size'),mean_tenure=('tenure_months','mean'),mean_hours=('hours_watched_per_week','mean'),mean_monthly_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
    premium=int(prof.loc[prof.mean_monthly_recharge.idxmax(),'segment_id']); risk=int(prof.loc[prof.churn_rate.idxmax(),'segment_id'])
    names={int(row.segment_id):('Premium' if row.segment_id==premium else 'At-Risk' if row.segment_id==risk else f"Segment {int(row.segment_id)+1}") for row in prof.itertuples()}
    actions={i:('VIP loyalty and premium support' if n=='Premium' else 'Proactive retention outreach' if n=='At-Risk' else 'Personalised plan education') for i,n in names.items()}
    s['segment_name']=s.segment_id.map(names); s[['subscriber_id','segment_id','segment_name']].to_csv(OUT/'segments.csv',index=False); prof['segment_name']=prof.segment_id.map(names); prof['recommended_action']=prof.segment_id.map(actions); prof.to_csv(OUT/'segment_profile.csv',index=False)
    new=scaler.transform([[4,15,520]])[0]; distances=np.linalg.norm(km.cluster_centers_-new,axis=1); assigned=int(np.argmin(distances)); print('new subscriber nearest',assigned,names[assigned],'distance',distances[assigned], 'predict',int(km.predict([new])[0]))
    # spend model only on retained customers; next-cycle outcome exists only for retained subscribers
    corr=s[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr(); corr.to_csv(OUT/'viewing_correlations.csv')
    print('correlation matrix\n',corr.to_string()); print('pairs >.9',[(a,b,float(corr.loc[a,b])) for i,a in enumerate(corr.columns) for b in corr.columns[i+1:] if abs(corr.loc[a,b])>.9])
    keep=s[s.churned.eq(0)].copy(); feat=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']; target=keep.next_cycle_recharge_inr
    Xtr,Xte,ytr,yte=train_test_split(keep[feat],target,test_size=.2,random_state=42)
    scores_reg={}; best_ridge=None
    for name,est in [('linear',LinearRegression()),('ridge',Ridge()),('lasso',Lasso(max_iter=10000))]:
        pipe=Pipeline([('scale',StandardScaler()),('model',est)])
        if name=='linear': fitted=pipe.fit(Xtr,ytr); cvscore=None
        else:
            gs=GridSearchCV(pipe,{'model__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]},cv=5,scoring='r2').fit(Xtr,ytr); fitted=gs.best_estimator_; cvscore=gs.best_score_
        pred=fitted.predict(Xte); scores_reg[name]={'alpha':fitted.named_steps['model'].alpha if name!='linear' else None,'cv_r2':cvscore,'test_r2':r2_score(yte,pred),'mae':mean_absolute_error(yte,pred),'rmse':mean_squared_error(yte,pred)**.5}
        if name=='ridge': best_ridge=fitted
        if name=='lasso': print('lasso zero features',[f for f,c in zip(feat,fitted.named_steps['model'].coef_) if c==0])
    # stability coefficients
    stability={}
    for name,est in [('linear',LinearRegression()),('ridge30',Ridge(alpha=30))]:
        co=[]
        for seed in range(5):
            sub=Xtr.sample(frac=.8,random_state=seed); yy=ytr.loc[sub.index]; p=Pipeline([('scale',StandardScaler()),('model',est)]).fit(sub,yy); co.append(p.named_steps['model'].coef_[feat.index('hours_watched_per_week')])
        stability[name]={'coefficients':co,'population_std':float(np.std(co,ddof=0))}
    (OUT/'spend_metrics.json').write_text(json.dumps({'regression':scores_reg,'stability':stability},indent=2))
    # test subscribers (including churners) get predictions from Ridge; target prediction is not clamped
    test=s.merge(scores.drop(columns=['churned'], errors='ignore'),on='subscriber_id',how='inner'); test['predicted_next_recharge_inr']=best_ridge.predict(test[feat]); test['revenue_at_risk_inr']=test.churn_probability*test.predicted_next_recharge_inr
    top=test.nlargest(15,'revenue_at_risk_inr')[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']]; top.to_csv(OUT/'retention_priority.csv',index=False)
    print('segment profiles\n',prof.to_string(index=False)); print('regression',scores_reg,'stability',stability); print('top15 risk sum',top.revenue_at_risk_inr.sum(),'churned',int(top.churned.sum()))
if __name__=='__main__': main()
