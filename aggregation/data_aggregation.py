import pandas as pd
from sqlalchemy import create_engine
import numpy as np

# Database connection
try:
    engine = create_engine("mysql+pymysql://root:root@localhost:3306/adventureworks")
    # Test connection
    with engine.connect() as conn:
        result = conn.execute("SHOW TABLES")
        tables = [row[0] for row in result]
        print(f"Available tables: {tables}")
except Exception as e:
    print(f"Database connection error: {e}")
    exit(1)

def aggregate_customer_data():
    """Aggregate customer data for analysis"""
    try:
        # First check if the required tables exist
        query_check = "SHOW TABLES LIKE '%customer%'"
        tables = pd.read_sql(query_check, engine)
        print(f"Customer-related tables: {list(tables.iloc[:,0])}")
        
        query = """
        SELECT 
            cf.customer_id,
            cf.age,
            cf.annual_income,
            cf.total_children,
            cf.profit,
            cf.marital_status,
            cf.gender,
            cf.education_level,
            cf.homeowner,
            COUNT(DISTINCT s.order_number) as total_orders,
            COALESCE(SUM(s.order_quantity), 0) as total_quantity_purchased,
            COALESCE(AVG(p.product_price), 0) as avg_product_price,
            MAX(s.order_date) as last_purchase_date,
            MIN(s.order_date) as first_purchase_date
        FROM customer_final cf
        LEFT JOIN all_sales_trans s ON cf.customer_id = s.customer_id
        LEFT JOIN products_final p ON s.product_id = p.product_id
        GROUP BY cf.customer_id
        """
        df = pd.read_sql(query, engine)
        
        # Calculate days since first purchase
        df['first_purchase_date'] = pd.to_datetime(df['first_purchase_date'])
        df['last_purchase_date'] = pd.to_datetime(df['last_purchase_date'])
        df['customer_lifetime_days'] = (df['last_purchase_date'] - df['first_purchase_date']).dt.days
        df['customer_lifetime_days'].fillna(0, inplace=True)
        
        # Encode categorical variables
        df['marital_status_encoded'] = df['marital_status'].map({'M': 1, 'S': 0})
        df['gender_encoded'] = df['gender'].map({'M': 1, 'F': 0})
        df['homeowner_encoded'] = df['homeowner'].map({'Y': 1, 'N': 0})
        
        # Education level encoding (ordinal)
        education_mapping = {
            'High School': 1,
            'Partial High School': 0,
            'Partial College': 2,
            'Bachelors': 3,
            'Graduate Degree': 4
        }
        df['education_level_encoded'] = df['education_level'].map(education_mapping)
        
        return df
    except Exception as e:
        print(f"Error in aggregate_customer_data: {e}")
        return pd.DataFrame()

def aggregate_product_data():
    """Aggregate product data for analysis"""
    query = """
    SELECT 
        p.product_id,
        p.product_name,
        p.product_price,
        p.product_cost,
        (p.product_price - p.product_cost) as profit_margin,
        pc.category_name,
        ps.subcategory_name,
        COUNT(s.order_number) as total_orders,
        SUM(s.order_quantity) as total_quantity_sold,
        SUM((p.product_price - p.product_cost) * s.order_quantity) as total_profit_generated
    FROM products_final p
    LEFT JOIN product_subcategories_final ps ON p.product_subcategory_id = ps.product_subcategory_id
    LEFT JOIN product_categories_final pc ON ps.product_category_id = pc.product_category_id
    LEFT JOIN all_sales_trans s ON p.product_id = s.product_id
    GROUP BY p.product_id
    """
    df = pd.read_sql(query, engine)
    return df

def aggregate_sales_data():
    """Aggregate sales data by time periods"""
    query = """
    SELECT 
        DATE_FORMAT(order_date, '%Y-%m') as year_month,
        YEAR(order_date) as year,
        MONTH(order_date) as month,
        COUNT(*) as total_orders,
        SUM(order_quantity) as total_quantity,
        COUNT(DISTINCT customer_id) as unique_customers,
        COUNT(DISTINCT product_id) as unique_products,
        AVG(order_quantity) as avg_order_quantity
    FROM all_sales_trans
    GROUP BY year_month, year, month
    ORDER BY year_month
    """
    df = pd.read_sql(query, engine)
    return df

def aggregate_territory_data():
    """Aggregate territory performance data"""
    query = """
    SELECT 
        t.territory_id,
        t.region,
        t.country,
        t.continent,
        COUNT(s.order_number) as total_orders,
        SUM(s.order_quantity) as total_quantity_sold,
        COUNT(DISTINCT s.customer_id) as unique_customers,
        COUNT(DISTINCT s.product_id) as unique_products_sold,
        AVG(s.order_quantity) as avg_order_quantity
    FROM territories_final t
    LEFT JOIN all_sales_trans s ON t.territory_id = s.territory_id
    GROUP BY t.territory_id
    """
    df = pd.read_sql(query, engine)
    return df

def save_aggregated_data():
    """Save all aggregated data to CSV files"""
    print("Aggregating customer data...")
    customer_agg = aggregate_customer_data()
    customer_agg.to_csv('d:/AdventureWorks/aggregation/customer_aggregated.csv', index=False)
    print(f"Customer aggregated data saved: {customer_agg.shape}")
    
    print("Aggregating product data...")
    product_agg = aggregate_product_data()
    product_agg.to_csv('d:/AdventureWorks/aggregation/product_aggregated.csv', index=False)
    print(f"Product aggregated data saved: {product_agg.shape}")
    
    print("Aggregating sales data...")
    sales_agg = aggregate_sales_data()
    sales_agg.to_csv('d:/AdventureWorks/aggregation/sales_aggregated.csv', index=False)
    print(f"Sales aggregated data saved: {sales_agg.shape}")
    
    print("Aggregating territory data...")
    territory_agg = aggregate_territory_data()
    territory_agg.to_csv('d:/AdventureWorks/aggregation/territory_aggregated.csv', index=False)
    print(f"Territory aggregated data saved: {territory_agg.shape}")
    
    return customer_agg, product_agg, sales_agg, territory_agg

if __name__ == "__main__":
    print("Starting data aggregation process...")
    customer_df, product_df, sales_df, territory_df = save_aggregated_data()
    print("\nAggregation Summary:")
    print("=" * 50)
    print(f"Customer records: {len(customer_df)}")
    print(f"Product records: {len(product_df)}")
    print(f"Sales time periods: {len(sales_df)}")
    print(f"Territory records: {len(territory_df)}")
    print("\nData aggregation completed successfully!")
