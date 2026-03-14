# config/personas.py — All SQL uses SQLite syntax
PERSONAS = {
  'executive': {
    'name': 'Executive Dashboard', 'icon': '📈',
    'kpis': [
      {'id':'churn_rate','label':'Overall Churn Rate',
       'sql':'SELECT ROUND(AVG(Churn)*100,2) FROM silver_customers',
       'format':'%','target':15.0,'direction':'lower_better'},
      {'id':'high_risk_count','label':'High Risk Customers',
       'sql':"SELECT COUNT(*) FROM gold_fact_customers WHERE risk_segment='High'",
       'format':'count','target':500,'direction':'lower_better'},
      {'id':'avg_satisfaction','label':'Avg Satisfaction Score',
       'sql':'SELECT ROUND(AVG(SatisfactionScore),2) FROM silver_customers',
       'format':'score','target':3.5,'direction':'higher_better'},
      {'id':'complaint_rate','label':'Complaint Rate',
       'sql':'SELECT ROUND(AVG(Complain)*100,1) FROM silver_customers',
       'format':'%','target':20.0,'direction':'lower_better'},
      {'id':'stream_events','label':'Live Stream Events',
       'sql':'SELECT COUNT(*) FROM bronze_stream_events',
       'format':'count','direction':'higher_better'},
    ]
  },
  'analyst': {
    'name': 'Analyst Dashboard', 'icon': '🔬',
    'kpis': [
      {'id':'model_auc','label':'Model AUC-ROC','format':'score','target':0.90},
      {'id':'new_cust_churn','label':'New Customer Churn Rate',
       'sql':'SELECT ROUND(AVG(Churn)*100,1) FROM silver_customers WHERE Tenure<=3',
       'format':'%','target':25.0},
      {'id':'single_churn','label':'Single Customer Churn Rate',
       "sql":"SELECT ROUND(AVG(Churn)*100,1) FROM silver_customers WHERE MaritalStatus='Single'",
       'format':'%'},
    ]
  },
  'operations': {
    'name': 'Operations Dashboard', 'icon': '⚙️',
    'kpis': [
      {'id':'urgent_actions','label':'Customers Needing Immediate Action',
       "sql":"SELECT COUNT(*) FROM gold_fact_customers WHERE risk_segment='High' AND Complain=1",
       'format':'count'},
      {'id':'avg_days_lapsed','label':'Avg Days Since Last Order (High Risk)',
       "sql":"SELECT ROUND(AVG(DaySinceLastOrder),1) FROM gold_fact_customers WHERE risk_segment='High'",
       'format':'days'},
    ]
  }
}
