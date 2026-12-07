"""Audit, clean, persist and query the synthetic source exports."""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT=Path(__file__).parent; RAW=ROOT/'data/raw'; CLEAN=ROOT/'data/clean'; OUT=ROOT/'outputs'
CLEAN.mkdir(parents=True,exist_ok=True); OUT.mkdir(exist_ok=True)

def main():
    """Run the Part A pipeline and write audit artifacts and SQLite tables."""
    s0=pd.read_csv(RAW/'subscribers.csv',dtype={'subscriber_id':str,'age':'string','payment_mode':'string','next_cycle_recharge_inr':'string'})
    r0=pd.read_csv(RAW/'recharges.csv',dtype={'amount_inr':'string','subscriber_id':str})
    audits=[]
    for name,df in [('subscribers',s0),('recharges',r0)]:
        for c in df.columns:
            audits.append({'table':name,'column':c,'dtype':str(df[c].dtype),'missing':int(df[c].isna().sum()),'missing_pct':100*df[c].isna().mean()})
    pd.DataFrame(audits).to_csv(OUT/'raw_audit.csv',index=False)
    # subscriber cleaning: exact duplicates only; retain missing values for model-side imputation
    s=s0.drop_duplicates().copy()
    s['city']=s['city'].astype('string').str.strip().str.lower().replace({'bangalore':'bengaluru','bombay':'mumbai','madras':'chennai','calcutta':'kolkata','new delhi':'delhi','hyd':'hyderabad'})
    citymap={x.lower():x for x in ['Chennai','Mumbai','Bengaluru','Delhi','Hyderabad','Pune','Kolkata']}
    s['city']=s['city'].map(citymap)
    s['auto_renew']=s['auto_renew'].astype('string').str.strip().str.lower().map({'yes':'Yes','y':'Yes','no':'No','n':'No'})
    s['age']=pd.to_numeric(s['age'],errors='coerce'); s.loc[~s.age.between(10,100),'age']=pd.NA
    for c in ['tenure_months','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','churned']:
        s[c]=pd.to_numeric(s[c],errors='coerce')
    s['next_cycle_recharge_inr']=pd.to_numeric(s['next_cycle_recharge_inr'],errors='coerce')
    # recharge cleaning
    r=r0.drop_duplicates().copy(); r=r[r.subscriber_id.isin(set(s.subscriber_id))].copy()
    r['status']=r.status.astype(str).str.strip().str.lower()
    r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce').dt.strftime('%Y-%m-%d')
    r['amount_inr']=pd.to_numeric(r.amount_inr,errors='coerce')
    monthly=s.set_index('subscriber_id').monthly_recharge_inr
    bad=r.amount_inr.isna(); r.loc[bad,'amount_inr']=r.loc[bad,'subscriber_id'].map(monthly)
    for c in ['amount_inr']: r[c]=pd.to_numeric(r[c],errors='coerce')
    plans=pd.read_csv(RAW/'plans.csv')
    s.to_csv(CLEAN/'subscribers.csv',index=False); r.to_csv(CLEAN/'recharges.csv',index=False); plans.to_csv(CLEAN/'plans.csv',index=False)
    with sqlite3.connect(ROOT/'data/tataplay.db') as con:
        s.to_sql('subscribers',con,if_exists='replace',index=False); r.to_sql('recharges',con,if_exists='replace',index=False); plans.to_sql('plans',con,if_exists='replace',index=False)
    (ROOT/'sql').mkdir(exist_ok=True)
    queries='''-- Q1 Revenue by plan\nSELECT p.plan_name, SUM(r.amount_inr) revenue_inr, AVG(r.amount_inr) avg_recharge_inr, COUNT(DISTINCT s.subscriber_id) subscribers FROM recharges r INNER JOIN subscribers s USING(subscriber_id) INNER JOIN plans p USING(plan_id) WHERE LOWER(r.status)='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;\n\n-- Q2 Subscribers with no successful recharge\nSELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id AND LOWER(r.status)='success' WHERE r.recharge_id IS NULL;\n\n-- Q3 Rank spenders within city\nWITH totals AS (SELECT s.city,s.subscriber_id,SUM(r.amount_inr) total FROM subscribers s JOIN recharges r USING(subscriber_id) WHERE LOWER(r.status)='success' GROUP BY s.city,s.subscriber_id) SELECT city,subscriber_id,total,RANK() OVER(PARTITION BY city ORDER BY total DESC) rnk,DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rnk,ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) rn FROM totals;\n\n-- Q4 Running total for TP00010\nSELECT recharge_id,recharge_date,amount_inr,SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) running_total FROM recharges WHERE subscriber_id='TP00010' AND LOWER(status)='success' ORDER BY recharge_date,recharge_id;\n'''
    (ROOT/'sql/queries.sql').write_text(queries)
    # Execute each SQL statement in Python and persist the returned result tables.
    qdir=OUT/'sql_results'; qdir.mkdir(exist_ok=True)
    uncommented='\n'.join(line for line in queries.splitlines() if not line.lstrip().startswith('--'))
    statements=[q.strip() for q in uncommented.split(';') if q.strip()]
    with sqlite3.connect(ROOT/'data/tataplay.db') as con:
        for i,q in enumerate(statements,1):
            result=pd.read_sql_query(q,con); result.to_csv(qdir/f'q{i}.csv',index=False)
    print('Part A complete',len(s),len(r),'rebuilt_amounts',int(bad.sum()))
    print('city_counts',s.city.value_counts().to_dict(),'auto',s.auto_renew.value_counts().to_dict(),'churn',int(s.churned.sum()))
    print('status',r.status.value_counts().to_dict(),'success_amount',r.loc[r.status.eq('success'),'amount_inr'].sum())
if __name__=='__main__': main()
