import pandas as pd
from sqlalchemy import create_engine
import matplotlib.pyplot as plt

# Database connection
engine = create_engine("mysql+pymysql://root:root@localhost:3306/adventureworks")

# 1. Top 10 Customers by Total Profit
insight1 = pd.read_sql("""
    SELECT customer_id, first_name, last_name, profit
    FROM customer_final
    ORDER BY profit DESC
    LIMIT 10
""", engine)
print("1. Top 10 Customers by Total Profit:\n", insight1, "\n")

# 2. Product Categories with the Highest Sales Volume
insight2 = pd.read_sql("""
    SELECT pc.category_name, SUM(s.order_quantity) AS total_sold
    FROM sales_2015_final s
    JOIN products_final p ON s.product_id = p.product_id
    JOIN product_subcategories_final ps ON p.product_subcategory_id = ps.product_subcategory_id
    JOIN product_categories_final pc ON ps.product_category_id = pc.product_category_id
    GROUP BY pc.category_name
    ORDER BY total_sold DESC
    LIMIT 5
""", engine)
print("2. Product Categories with the Highest Sales Volume:\n", insight2, "\n")

# 3. Year-over-Year Sales Growth
insight3 = pd.read_sql("""
    SELECT '2015' AS year, SUM(order_quantity) AS total_sales FROM sales_2015_final
    UNION ALL
    SELECT '2016', SUM(order_quantity) FROM sales_2016_final
    UNION ALL
    SELECT '2017', SUM(order_quantity) FROM sales_2017_final
""", engine)
print("3. Year-over-Year Sales Growth:\n", insight3, "\n")

# 4. Most Profitable Product
insight4 = pd.read_sql("""
    SELECT p.product_name, SUM((p.product_price - p.product_cost) * s.order_quantity) AS total_profit
    FROM all_sales_trans s
    JOIN products_final p ON s.product_id = p.product_id
    GROUP BY p.product_name
    ORDER BY total_profit DESC
    LIMIT 1
""", engine)
print("4. Most Profitable Product:\n", insight4, "\n")

# 5. Customer Demographics: Homeowners vs. Non-Homeowners
insight5 = pd.read_sql("""
    SELECT homeowner, COUNT(*) AS num_customers
    FROM customer_final
    GROUP BY homeowner
""", engine)
print("5. Customer Demographics: Homeowners vs. Non-Homeowners:\n", insight5, "\n")

# 6. Average Age of Customers by Marital Status
insight6 = pd.read_sql("""
    SELECT marital_status, AVG(age) AS avg_age
    FROM customer_final
    GROUP BY marital_status
""", engine)
print("6. Average Age of Customers by Marital Status:\n", insight6, "\n")

# 7. Top 5 Territories by Sales
insight7 = pd.read_sql("""
    SELECT t.region, t.country, SUM(s.order_quantity) AS total_sales
    FROM all_sales_trans s
    JOIN territories_final t ON s.territory_id = t.territory_id
    GROUP BY t.region, t.country
    ORDER BY total_sales DESC
    LIMIT 5
""", engine)
print("7. Top 5 Territories by Sales:\n", insight7, "\n")

# 8. Education Level Distribution Among Customers
insight8 = pd.read_sql("""
    SELECT education_level, COUNT(*) AS num_customers
    FROM customer_final
    GROUP BY education_level
    ORDER BY num_customers DESC
""", engine)
print("8. Education Level Distribution Among Customers:\n", insight8, "\n")

# 9. Product Price vs. Cost Analysis (Top 5 by Margin)
insight9 = pd.read_sql("""
    SELECT product_name, product_price, product_cost, (product_price - product_cost) AS margin
    FROM products_final
    ORDER BY margin DESC
    LIMIT 5
""", engine)
print("9. Product Price vs. Cost Analysis (Top 5 by Margin):\n", insight9, "\n")

# 10. Repeat Customers (Customers with More Than 1 Order)
insight10 = pd.read_sql("""
    SELECT customer_id, COUNT(*) AS num_orders
    FROM all_sales_trans
    GROUP BY customer_id
    HAVING num_orders > 1
    ORDER BY num_orders DESC
    LIMIT 10
""", engine)
print("10. Repeat Customers (Customers with More Than 1 Order):\n", insight10, "\n")
