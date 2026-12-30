-- complaints
SELECT complains, COUNT(*) AS customers, SUM(churn) AS churned, ROUND(100.0*AVG(churn),2) AS churn_pct FROM customers GROUP BY complains;

-- tariff
SELECT tariff_plan, COUNT(*) AS customers, SUM(churn) AS churned, ROUND(100.0*AVG(churn),2) AS churn_pct FROM customers GROUP BY tariff_plan;

-- tenure
WITH segmented AS (SELECT *, CASE WHEN subscription_length < 12 THEN 'Under 12' WHEN subscription_length < 24 THEN '12–23' WHEN subscription_length < 36 THEN '24–35' ELSE '36+' END AS tenure_band FROM customers) SELECT tenure_band, COUNT(*) AS customers, SUM(churn) AS churned, ROUND(100.0*AVG(churn),2) AS churn_pct FROM segmented GROUP BY tenure_band ORDER BY MIN(subscription_length);

-- usage
SELECT churn, COUNT(*) AS customers, ROUND(AVG(seconds_of_use),2) AS avg_call_seconds, ROUND(AVG(frequency_of_sms),2) AS avg_sms, ROUND(AVG(customer_value),2) AS avg_value_score FROM customers GROUP BY churn;
