-- Q1 Revenue by plan
SELECT p.plan_name, SUM(r.amount_inr) revenue_inr, AVG(r.amount_inr) avg_recharge_inr, COUNT(DISTINCT s.subscriber_id) subscribers FROM recharges r INNER JOIN subscribers s USING(subscriber_id) INNER JOIN plans p USING(plan_id) WHERE LOWER(r.status)='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;

-- Q2 Subscribers with no successful recharge
SELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id AND LOWER(r.status)='success' WHERE r.recharge_id IS NULL;

-- Q3 Rank spenders within city
WITH totals AS (SELECT s.city,s.subscriber_id,SUM(r.amount_inr) total FROM subscribers s JOIN recharges r USING(subscriber_id) WHERE LOWER(r.status)='success' GROUP BY s.city,s.subscriber_id) SELECT city,subscriber_id,total,RANK() OVER(PARTITION BY city ORDER BY total DESC) rnk,DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rnk,ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) rn FROM totals;

-- Q4 Running total for TP00010
SELECT recharge_id,recharge_date,amount_inr,SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) running_total FROM recharges WHERE subscriber_id='TP00010' AND LOWER(status)='success' ORDER BY recharge_date,recharge_id;
