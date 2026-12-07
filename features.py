"""Shared point-in-time feature construction for churn modelling and copilot."""
from pathlib import Path
import pandas as pd
SNAP=pd.Timestamp('2026-03-31')
NUMERIC=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CATEGORICAL=['city','plan_id','payment_mode','auto_renew']
FEATURES=NUMERIC+CATEGORICAL

def build_features(subscribers,recharges):
    """Return one row per subscriber with recharge aggregates available at snapshot."""
    s=subscribers.copy(); r=recharges.copy(); r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce')
    r=r[r.recharge_date.le(SNAP)]
    r['status']=r.status.astype(str).str.lower()
    g=[]
    for sid,x in r.groupby('subscriber_id'):
        succ=x[x.status.eq('success')]; fail=x[x.status.eq('failed')]
        g.append({'subscriber_id':sid,'n_success_6m':len(succ),'n_failed_6m':len(fail),'recency_days':(SNAP-succ.recharge_date.max()).days if len(succ) else float('nan')})
    agg=pd.DataFrame(g,columns=['subscriber_id','n_success_6m','n_failed_6m','recency_days'])
    s=s.merge(agg,on='subscriber_id',how='left'); s[['n_success_6m','n_failed_6m']]=s[['n_success_6m','n_failed_6m']].fillna(0)
    return s
