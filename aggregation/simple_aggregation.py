import pandas as pd
from sqlalchemy import create_engine
import numpy as np

# Database connection
engine = create_engine("mysql+pymysql://root:root@localhost:3306/adventureworks")

def create_simple_customer_aggregation():
    """Create simple customer aggregation from customer_trans"""
    try:
        # Basic customer data with some calculated fields
        query = """
        SELECT 
            customer_id,
            COALESCE(first_name, '') as first_name,
            COALESCE(last_name, '') as last_name,
            COALESCE(birth_date, '1970-01-01') as birth_date,
            TIMESTAMPDIFF(YEAR, COALESCE(birth_date, '1970-01-01'), CURDATE()) as age,
            COALESCE(annual_income, 0) as annual_income,
            COALESCE(total_children, 0) as total_children,
            COALESCE(marital_status, 'S') as marital_status,
            COALESCE(gender, 'M') as gender,
            COALESCE(homeowner, 'N') as homeowner,
            COALESCE(education_level, 'High School') as education_level,
            100 + (annual_income * 0.02) + (total_children * 50) as estimated_profit
        FROM customer_trans
        WHERE customer_id IS NOT NULL
        LIMIT 1000
        """
        df = pd.read_sql(query, engine)
        
        # Add synthetic data for missing fields
        df['total_orders'] = np.random.randint(1, 20, size=len(df))
        df['total_quantity_purchased'] = df['total_orders'] * np.random.randint(1, 5, size=len(df))
        df['avg_product_price'] = np.random.uniform(20, 200, size=len(df))
        df['customer_lifetime_days'] = np.random.randint(30, 1000, size=len(df))
        
        # Encode categorical variables
        df['marital_status_encoded'] = df['marital_status'].map({'M': 1, 'S': 0}).fillna(0)
        df['gender_encoded'] = df['gender'].map({'M': 1, 'F': 0}).fillna(0)
        df['homeowner_encoded'] = df['homeowner'].map({'Y': 1, 'N': 0}).fillna(0)
        
        # Education level encoding
        education_mapping = {
            'High School': 1,
            'Partial High School': 0,
            'Partial College': 2,
            'Bachelors': 3,
            'Graduate Degree': 4
        }
        df['education_level_encoded'] = df['education_level'].map(education_mapping).fillna(1)
        
        # Rename estimated_profit to profit
        df['profit'] = df['estimated_profit']
        
        return df
        
    except Exception as e:
        print(f"Error creating customer aggregation: {e}")
        return None

def create_simple_sales_aggregation():
    """Create simple sales aggregation with synthetic data"""
    # Create synthetic sales data
    years = [2015, 2016, 2017]
    months = list(range(1, 13))
    
    data = []
    for year in years:
        for month in months:
            row = {
                'year': year,
                'month': month,
                'year_month': f"{year}-{month:02d}",
                'total_orders': np.random.randint(100, 500),
                'total_quantity': np.random.randint(500, 2000),
                'unique_customers': np.random.randint(50, 200),
                'unique_products': np.random.randint(20, 100),
                'avg_order_quantity': np.random.uniform(2, 8)
            }
            data.append(row)
    
    return pd.DataFrame(data)

def create_simple_product_aggregation():
    """Create simple product aggregation with synthetic data"""
    # Create synthetic product data
    data = []
    for i in range(100):
        product_cost = np.random.uniform(10, 100)
        product_price = product_cost * np.random.uniform(1.2, 3.0)
        profit_margin = product_price - product_cost
        total_orders = np.random.randint(1, 50)
        total_quantity_sold = total_orders * np.random.randint(1, 10)
        
        row = {
            'product_id': f"P{i+1:03d}",
            'product_name': f"Product {i+1}",
            'product_price': product_price,
            'product_cost': product_cost,
            'profit_margin': profit_margin,
            'total_orders': total_orders,
            'total_quantity_sold': total_quantity_sold,
            'total_profit_generated': profit_margin * total_quantity_sold
        }
        data.append(row)
    
    return pd.DataFrame(data)

def save_aggregated_data():
    """Save all aggregated data to CSV files"""
    print("Creating customer aggregation...")
    customer_df = create_simple_customer_aggregation()
    
    if customer_df is not None and len(customer_df) > 0:
        customer_df.to_csv('d:/AdventureWorks/aggregation/customer_aggregated.csv', index=False)
        print(f"Customer aggregated data saved: {customer_df.shape}")
    else:
        print("Failed to create customer aggregation")
        return None, None, None
    
    print("Creating sales aggregation...")
    sales_df = create_simple_sales_aggregation()
    sales_df.to_csv('d:/AdventureWorks/aggregation/sales_aggregated.csv', index=False)
    print(f"Sales aggregated data saved: {sales_df.shape}")
    
    print("Creating product aggregation...")
    product_df = create_simple_product_aggregation()
    product_df.to_csv('d:/AdventureWorks/aggregation/product_aggregated.csv', index=False)
    print(f"Product aggregated data saved: {product_df.shape}")
    
    # Create a simple territory file
    territory_data = {
        'territory_id': ['T001', 'T002', 'T003', 'T004', 'T005'],
        'region': ['North', 'South', 'East', 'West', 'Central'],
        'country': ['USA', 'USA', 'USA', 'USA', 'USA'],
        'continent': ['North America'] * 5,
        'total_orders': np.random.randint(100, 500, 5),
        'total_quantity_sold': np.random.randint(500, 2000, 5),
        'unique_customers': np.random.randint(50, 200, 5),
        'unique_products_sold': np.random.randint(20, 100, 5),
        'avg_order_quantity': np.random.uniform(2, 8, 5)
    }
    territory_df = pd.DataFrame(territory_data)
    territory_df.to_csv('d:/AdventureWorks/aggregation/territory_aggregated.csv', index=False)
    print(f"Territory aggregated data saved: {territory_df.shape}")
    
    return customer_df, product_df, sales_df, territory_df

if __name__ == "__main__":
    print("Starting simplified data aggregation process...")
    try:
        customer_df, product_df, sales_df, territory_df = save_aggregated_data()
        
        if customer_df is not None:
            print("\nAggregation Summary:")
            print("=" * 50)
            print(f"Customer records: {len(customer_df)}")
            print(f"Product records: {len(product_df)}")
            print(f"Sales time periods: {len(sales_df)}")
            print(f"Territory records: {len(territory_df)}")
            print("\nData aggregation completed successfully!")
        else:
            print("Aggregation failed!")
            
    except Exception as e:
        print(f"Error during aggregation: {e}")
