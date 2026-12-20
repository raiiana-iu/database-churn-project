import pandas as pd
from sqlalchemy import text
from database import engine

# read file by pandas
df = pd.read_csv("data/customers.csv")

df.columns = [
    "customer_id",
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "tenure",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract",
    "paperless_billing",
    "payment_method",
    "monthly_charges",
    "total_charges",
    "churn"
]


df["total_charges"] = pd.to_numeric(
    df["total_charges"], errors="coerce"
)

df = df.drop_duplicates(subset="customer_id")

with engine.begin() as conn:
    count = conn.execute(
        text("SELECT COUNT(*) FROM customers")
    ).scalar()

    if count == 0:
        df.to_sql(
            "customers",
            conn,
            if_exists="append",
            index=False
        )
        print(f"Successfully imported {len(df)} customers!")
    else:
        print(f"Table already contains {count} customers.")
