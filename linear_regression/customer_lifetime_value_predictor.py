import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

class CustomerLifetimeValuePredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        
    def load_data(self):
        """Load the aggregated customer data"""
        try:
            customer_df = pd.read_csv('d:/AdventureWorks/aggregation/customer_aggregated.csv')
            return customer_df
        except FileNotFoundError:
            print("Customer aggregated data file not found. Please run aggregation first.")
            return None
    
    def prepare_data(self, customer_df):
        """Prepare data for Customer Lifetime Value prediction"""
        # Select features for predicting customer lifetime value (profit)
        features = [
            'age', 
            'annual_income', 
            'total_children', 
            'total_orders',
            'total_quantity_purchased', 
            'avg_product_price', 
            'customer_lifetime_days',
            'marital_status_encoded', 
            'gender_encoded', 
            'homeowner_encoded', 
            'education_level_encoded'
        ]
        
        # Target variable is profit (Customer Lifetime Value)
        target = 'profit'
        
        # Remove rows with missing values
        df_clean = customer_df.dropna(subset=features + [target])
        
        X = df_clean[features]
        y = df_clean[target]
        
        self.feature_names = features
        
        return X, y
    
    def train_model(self, X, y):
        """Train the Customer Lifetime Value prediction model"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale the features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train the model
        self.model = LinearRegression()
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'y_test': y_test,
            'y_pred': y_pred,
            'X_test': X_test,
            'X_train': X_train
        }
    
    def predict_customer_lifetime_value(self, age, annual_income, total_children, total_orders, 
                                       total_quantity_purchased, avg_product_price, customer_lifetime_days,
                                       marital_status, gender, homeowner, education_level):
        """Predict Customer Lifetime Value based on input features"""
        if self.model is None or self.scaler is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Encode categorical variables
        marital_status_encoded = 1 if marital_status.upper() == 'M' else 0
        gender_encoded = 1 if gender.upper() == 'M' else 0
        homeowner_encoded = 1 if homeowner.upper() == 'Y' else 0
        
        education_mapping = {
            'HIGH SCHOOL': 1,
            'PARTIAL HIGH SCHOOL': 0,
            'PARTIAL COLLEGE': 2,
            'BACHELORS': 3,
            'GRADUATE DEGREE': 4
        }
        education_level_encoded = education_mapping.get(education_level.upper(), 2)
        
        # Prepare input data
        input_data = np.array([[
            age, annual_income, total_children, total_orders,
            total_quantity_purchased, avg_product_price, customer_lifetime_days,
            marital_status_encoded, gender_encoded, homeowner_encoded,
            education_level_encoded
        ]])
        
        # Scale the input
        input_scaled = self.scaler.transform(input_data)
        
        # Make prediction
        prediction = self.model.predict(input_scaled)[0]
        
        return prediction
    
    def get_feature_importance(self):
        """Get feature importance from the trained model"""
        if self.model is None:
            print("Model not trained yet.")
            return None
        
        # Get coefficients (feature importance for linear regression)
        coefficients = self.model.coef_
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Coefficient': coefficients,
            'Abs_Coefficient': np.abs(coefficients)
        })
        
        # Sort by absolute coefficient value
        feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)
        
        return feature_importance
    
    def plot_results(self, results):
        """Plot actual vs predicted values"""
        plt.figure(figsize=(10, 6))
        
        # Actual vs Predicted scatter plot
        plt.subplot(1, 2, 1)
        plt.scatter(results['y_test'], results['y_pred'], alpha=0.5)
        plt.plot([results['y_test'].min(), results['y_test'].max()], 
                [results['y_test'].min(), results['y_test'].max()], 'r--', lw=2)
        plt.xlabel('Actual Customer Lifetime Value')
        plt.ylabel('Predicted Customer Lifetime Value')
        plt.title(f'Actual vs Predicted\nR² = {results["r2"]:.4f}')
        
        # Residuals plot
        plt.subplot(1, 2, 2)
        residuals = results['y_test'] - results['y_pred']
        plt.scatter(results['y_pred'], residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Customer Lifetime Value')
        plt.ylabel('Residuals')
        plt.title('Residuals Plot')
        
        plt.tight_layout()
        plt.show()
    
    def train_and_evaluate(self):
        """Complete training and evaluation pipeline"""
        print("Loading customer data...")
        customer_df = self.load_data()
        
        if customer_df is None:
            return None
        
        print(f"Data loaded: {customer_df.shape}")
        
        # Prepare data
        print("Preparing data for training...")
        X, y = self.prepare_data(customer_df)
        print(f"Features: {X.shape}, Target: {y.shape}")
        
        # Train model
        print("Training Customer Lifetime Value prediction model...")
        results = self.train_model(X, y)
        
        # Display results
        print("\n" + "="*60)
        print("CUSTOMER LIFETIME VALUE PREDICTION MODEL RESULTS")
        print("="*60)
        print(f"R² Score: {results['r2']:.4f}")
        print(f"Mean Absolute Error: ${results['mae']:.2f}")
        print(f"Root Mean Squared Error: ${np.sqrt(results['mse']):.2f}")
        
        # Feature importance
        print("\nFeature Importance (Top 5):")
        print("-" * 40)
        feature_importance = self.get_feature_importance()
        print(feature_importance.head().to_string(index=False))
        
        return results

def main():
    """Main function to train and test Customer Lifetime Value prediction"""
    clv_predictor = CustomerLifetimeValuePredictor()
    
    # Train the model
    results = clv_predictor.train_and_evaluate()
    
    if results is None:
        print("Training failed. Please check if aggregated data exists.")
        return
    
    # Interactive prediction
    print("\n" + "="*60)
    print("CUSTOMER LIFETIME VALUE PREDICTION")
    print("="*60)
    
    while True:
        print("\nChoose an option:")
        print("1. Predict Customer Lifetime Value")
        print("2. Exit")
        
        choice = input("\nEnter your choice (1-2): ").strip()
        
        if choice == '1':
            print("\n--- Customer Lifetime Value Prediction ---")
            try:
                age = int(input("Enter customer age: "))
                annual_income = float(input("Enter annual income: "))
                total_children = int(input("Enter total children: "))
                total_orders = int(input("Enter total orders: "))
                total_quantity_purchased = int(input("Enter total quantity purchased: "))
                avg_product_price = float(input("Enter average product price: "))
                customer_lifetime_days = int(input("Enter customer lifetime in days: "))
                marital_status = input("Enter marital status (M/S): ").strip()
                gender = input("Enter gender (M/F): ").strip()
                homeowner = input("Is homeowner? (Y/N): ").strip()
                education_level = input("Enter education level (High School/Partial High School/Partial College/Bachelors/Graduate Degree): ").strip()
                
                prediction = clv_predictor.predict_customer_lifetime_value(
                    age, annual_income, total_children, total_orders,
                    total_quantity_purchased, avg_product_price, customer_lifetime_days,
                    marital_status, gender, homeowner, education_level
                )
                
                print(f"\n🎯 Predicted Customer Lifetime Value: ${prediction:.2f}")
                
                # Provide interpretation
                if prediction > 2000:
                    print("📈 HIGH VALUE CUSTOMER - Focus on retention strategies")
                elif prediction > 1000:
                    print("📊 MEDIUM VALUE CUSTOMER - Growth opportunity")
                else:
                    print("📉 LOW VALUE CUSTOMER - Consider cost-effective engagement")
                
            except ValueError:
                print("Invalid input. Please enter numeric values where required.")
        
        elif choice == '2':
            print("Thank you for using Customer Lifetime Value Predictor!")
            break
        
        else:
            print("Invalid choice. Please enter 1 or 2.")

if __name__ == "__main__":
    main()
