import pandas as pd
from sqlalchemy import create_engine

# Database connection
engine = create_engine("mysql+pymysql://root:root@localhost:3306/adventureworks")

try:
    # Check available tables
    tables_query = "SHOW TABLES"
    tables_df = pd.read_sql(tables_query, engine)
    print("Available tables:")
    for table in tables_df.iloc[:,0]:
        print(f"- {table}")
        
    # Check customer_trans table structure (if it exists)
    try:
        customer_sample = pd.read_sql("SELECT * FROM customer_trans LIMIT 5", engine)
        print(f"\nCustomer_trans sample data:\n{customer_sample}")
        print(f"Customer_trans columns: {customer_sample.columns.tolist()}")
    except:
        print("customer_trans table not found")
        
    # Check if customer_final exists
    try:
        customer_final_sample = pd.read_sql("SELECT * FROM customer_final LIMIT 5", engine)
        print(f"\nCustomer_final sample data:\n{customer_final_sample}")
        print(f"Customer_final columns: {customer_final_sample.columns.tolist()}")
    except:
        print("customer_final table not found")
        
except Exception as e:
    print(f"Error: {e}")
