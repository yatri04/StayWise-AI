from src.warehouse.sqlite_client import execute_many

BRONZE_DDL = '''
CREATE TABLE IF NOT EXISTS bronze_raw_customers (
    _ingested_at    TEXT DEFAULT (datetime('now')),
    _source_file    TEXT,
    _batch_id       TEXT,
    CustomerID      INTEGER,
    Churn           INTEGER,
    Tenure          REAL,
    PreferredLoginDevice  TEXT,
    CityTier        INTEGER,
    WarehouseToHome REAL,
    PreferredPaymentMode  TEXT,
    Gender          TEXT,
    HourSpendOnApp  REAL,
    NumberOfDeviceRegistered  INTEGER,
    PreferedOrderCat          TEXT,
    SatisfactionScore         INTEGER,
    MaritalStatus             TEXT,
    NumberOfAddress           INTEGER,
    Complain                  INTEGER,
    OrderAmountHikeFromlastYear REAL,
    CouponUsed      REAL,
    OrderCount      REAL,
    DaySinceLastOrder REAL,
    CashbackAmount  REAL
)'''

BRONZE_STREAM_DDL = '''
CREATE TABLE IF NOT EXISTS bronze_stream_events (
    _ingested_at    TEXT DEFAULT (datetime('now')),
    _source_file    TEXT,
    _batch_id       TEXT,
    CustomerID      INTEGER,
    EventTimestamp  TEXT,
    Churn           INTEGER,
    Tenure          REAL,
    PreferredLoginDevice  TEXT,
    CityTier        INTEGER,
    WarehouseToHome REAL,
    PreferredPaymentMode  TEXT,
    Gender          TEXT,
    HourSpendOnApp  REAL,
    NumberOfDeviceRegistered  INTEGER,
    PreferedOrderCat          TEXT,
    SatisfactionScore         INTEGER,
    MaritalStatus             TEXT,
    NumberOfAddress           INTEGER,
    Complain                  INTEGER,
    OrderAmountHikeFromlastYear REAL,
    CouponUsed      REAL,
    OrderCount      REAL,
    DaySinceLastOrder REAL,
    CashbackAmount  REAL
)'''

SILVER_DDL = '''
CREATE TABLE IF NOT EXISTS silver_customers (
    CustomerID      INTEGER PRIMARY KEY,
    Tenure          REAL NOT NULL,
    PreferredLoginDevice TEXT NOT NULL,
    CityTier        INTEGER NOT NULL,
    WarehouseToHome REAL,
    PreferredPaymentMode TEXT NOT NULL,
    Gender          TEXT NOT NULL,
    HourSpendOnApp  REAL,
    NumberOfDeviceRegistered INTEGER,
    PreferedOrderCat  TEXT,
    SatisfactionScore INTEGER NOT NULL,
    MaritalStatus   TEXT,
    NumberOfAddress INTEGER,
    Complain        INTEGER DEFAULT 0,
    OrderAmountHikeFromlastYear REAL,
    CouponUsed      REAL,
    OrderCount      REAL,
    DaySinceLastOrder REAL,
    CashbackAmount  REAL,
    Churn           INTEGER NOT NULL,
    TenureGroup     TEXT,
    EngagementScore REAL,
    IsNewCustomer   INTEGER,
    HasComplaint    INTEGER,
    IsLapsing       INTEGER,
    _processed_at   TEXT DEFAULT (datetime('now'))
)'''

GOLD_DDL = [
'''CREATE TABLE IF NOT EXISTS gold_dim_payment (
    payment_sk   INTEGER PRIMARY KEY,
    payment_mode TEXT NOT NULL,
    is_digital   INTEGER,
    category     TEXT
)''',
'''CREATE TABLE IF NOT EXISTS gold_dim_device (
    device_sk   INTEGER PRIMARY KEY,
    device_name TEXT NOT NULL,
    device_type TEXT
)''',
'''CREATE TABLE IF NOT EXISTS gold_dim_city (
    city_sk   INTEGER PRIMARY KEY,
    tier      INTEGER NOT NULL,
    tier_label TEXT,
    is_metro  INTEGER
)''',
'''CREATE TABLE IF NOT EXISTS gold_fact_customers (
    customer_sk       INTEGER PRIMARY KEY,
    CustomerID        INTEGER NOT NULL,
    payment_sk        INTEGER REFERENCES gold_dim_payment(payment_sk),
    device_sk         INTEGER REFERENCES gold_dim_device(device_sk),
    city_sk           INTEGER REFERENCES gold_dim_city(city_sk),
    Tenure            REAL,
    HourSpendOnApp    REAL,
    SatisfactionScore INTEGER,
    Complain          INTEGER,
    OrderCount        REAL,
    CouponUsed        REAL,
    DaySinceLastOrder REAL,
    CashbackAmount    REAL,
    EngagementScore   REAL,
    Churn             INTEGER,
    churn_probability REAL,
    risk_segment      TEXT,
    cluster_id        INTEGER,
    _loaded_at        TEXT DEFAULT (datetime('now'))
)''',
'''CREATE TABLE IF NOT EXISTS gold_ml_predictions (
    CustomerID        INTEGER,
    churn_probability REAL,
    risk_segment      TEXT,
    cluster_id        INTEGER,
    model_version     TEXT,
    scored_at         TEXT DEFAULT (datetime('now'))
)'''
]

SEMANTIC_VIEWS = [
'''CREATE VIEW IF NOT EXISTS semantic_kpi_summary AS
SELECT
    COUNT(*)                                     AS total_customers,
    ROUND(AVG(Churn)*100, 2)                     AS churn_rate_pct,
    SUM(CASE WHEN risk_segment='High' THEN 1 ELSE 0 END) AS high_risk_count,
    ROUND(AVG(SatisfactionScore), 2)             AS avg_satisfaction,
    ROUND(AVG(Complain)*100, 1)                  AS complaint_rate_pct,
    ROUND(SUM(CASE WHEN risk_segment='High'
              THEN CashbackAmount ELSE 0 END), 0) AS cashback_at_risk
FROM gold_fact_customers''',
'''CREATE VIEW IF NOT EXISTS semantic_churn_by_tenure AS
SELECT TenureGroup,
       COUNT(*)                    AS customer_count,
       ROUND(AVG(Churn)*100, 1)    AS churn_rate
FROM silver_customers
GROUP BY TenureGroup
ORDER BY churn_rate DESC''',
'''CREATE VIEW IF NOT EXISTS semantic_high_risk_actions AS
SELECT f.CustomerID, f.churn_probability, f.risk_segment,
       s.Tenure, s.SatisfactionScore, s.Complain,
       s.DaySinceLastOrder, s.PreferredPaymentMode,
       s.MaritalStatus, f.cluster_id
FROM gold_fact_customers f
JOIN silver_customers s ON f.CustomerID = s.CustomerID
WHERE f.risk_segment = 'High'
ORDER BY f.churn_probability DESC'''
]

def create_all_schemas():
    stmts = [BRONZE_DDL, BRONZE_STREAM_DDL, SILVER_DDL] + GOLD_DDL + SEMANTIC_VIEWS
    execute_many(stmts)
    print('All SQLite tables and views created')
