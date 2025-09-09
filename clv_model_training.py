"""
Customer Lifetime Value (CLV) Model Training Script
This script trains a linear regression model to predict CLV and exports it using pickle
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import os
from datetime import datetime

class CLVModelTrainer:
    def __init__(self, data_path="aggregation/customer_aggregated.csv"):
        """Initialize the CLV model trainer"""
        self.data_path = data_path
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.model_metrics = {}
        
    def load_and_prepare_data(self):
        """Load and prepare the customer data for training"""
        print("Loading customer data...")
        
        # Load the aggregated customer data
        self.df = pd.read_csv(self.data_path)
        print(f"Loaded {len(self.df)} customer records")
        
        # Select features for the model
        self.feature_columns = [
            'age', 'annual_income', 'total_children', 'total_orders',
            'total_quantity_purchased', 'avg_product_price', 'customer_lifetime_days',
            'marital_status_encoded', 'gender_encoded', 'homeowner_encoded', 
            'education_level_encoded'
        ]
        
        # Target variable (Customer Lifetime Value)
        target_column = 'profit'  # Using profit as CLV proxy
        
        # Prepare features and target
        X = self.df[self.feature_columns].copy()
        y = self.df[target_column].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        y = y.fillna(y.median())
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print("\nFeature columns:")
        for i, col in enumerate(self.feature_columns, 1):
            print(f"{i:2d}. {col}")
        
        return X, y
    
    def train_model(self, test_size=0.2, random_state=42):
        """Train the CLV prediction model"""
        print("\n" + "="*50)
        print("TRAINING CUSTOMER LIFETIME VALUE MODEL")
        print("="*50)
        
        # Load and prepare data
        X, y = self.load_and_prepare_data()
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTraining set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Scale the features
        print("\nScaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train the model
        print("Training linear regression model...")
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        # Store metrics
        self.model_metrics = {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'feature_columns': self.feature_columns,
            'n_samples': len(X),
            'n_features': len(self.feature_columns)
        }
        
        # Display results
        self.display_results()
        
        # Feature importance
        self.display_feature_importance()
        
        return X_test, y_test, y_test_pred
    
    def display_results(self):
        """Display training results"""
        print("\n" + "="*50)
        print("MODEL PERFORMANCE METRICS")
        print("="*50)
        
        print(f"Training R² Score:     {self.model_metrics['train_r2']:.4f}")
        print(f"Test R² Score:         {self.model_metrics['test_r2']:.4f}")
        print(f"Training MAE:          ${self.model_metrics['train_mae']:.2f}")
        print(f"Test MAE:              ${self.model_metrics['test_mae']:.2f}")
        print(f"Training RMSE:         ${self.model_metrics['train_rmse']:.2f}")
        print(f"Test RMSE:             ${self.model_metrics['test_rmse']:.2f}")
        
        # Model interpretation
        if self.model_metrics['test_r2'] > 0.9:
            print("\n🎯 EXCELLENT MODEL PERFORMANCE!")
        elif self.model_metrics['test_r2'] > 0.8:
            print("\n✅ GOOD MODEL PERFORMANCE!")
        elif self.model_metrics['test_r2'] > 0.6:
            print("\n⚠️  MODERATE MODEL PERFORMANCE")
        else:
            print("\n❌ POOR MODEL PERFORMANCE - Consider feature engineering")
    
    def display_feature_importance(self):
        """Display feature importance based on coefficients"""
        print("\n" + "="*50)
        print("FEATURE IMPORTANCE (Coefficients)")
        print("="*50)
        
        # Get feature importance
        feature_importance = pd.DataFrame({
            'Feature': self.feature_columns,
            'Coefficient': self.model.coef_,
            'Abs_Coefficient': np.abs(self.model.coef_)
        }).sort_values('Abs_Coefficient', ascending=False)
        
        for idx, row in feature_importance.iterrows():
            impact = "↗️ Positive" if row['Coefficient'] > 0 else "↘️ Negative"
            print(f"{row['Feature']:<25} {row['Coefficient']:>10.2f} ({impact})")
    
    def save_model(self, model_dir="models"):
        """Save the trained model and scaler using pickle"""
        print(f"\n" + "="*50)
        print("SAVING MODEL TO DISK")
        print("="*50)
        
        # Create models directory if it doesn't exist
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(model_dir, "clv_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✅ Model saved: {model_path}")
        
        # Save scaler
        scaler_path = os.path.join(model_dir, "clv_scaler.pkl")
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"✅ Scaler saved: {scaler_path}")
        
        # Save feature columns and metadata
        metadata_path = os.path.join(model_dir, "clv_metadata.pkl")
        metadata = {
            'feature_columns': self.feature_columns,
            'metrics': self.model_metrics,
            'model_type': 'Linear Regression',
            'target_variable': 'Customer Lifetime Value (CLV)'
        }
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"✅ Metadata saved: {metadata_path}")
        
        print(f"\n📁 All model files saved in: {os.path.abspath(model_dir)}")
        return model_path, scaler_path, metadata_path
    
    def predict_single_customer(self, customer_data):
        """Make a prediction for a single customer"""
        # Convert to DataFrame if it's a dict
        if isinstance(customer_data, dict):
            customer_df = pd.DataFrame([customer_data])
        else:
            customer_df = customer_data.copy()
        
        # Ensure all feature columns are present
        for col in self.feature_columns:
            if col not in customer_df.columns:
                customer_df[col] = 0  # Default value
        
        # Select and order features
        X = customer_df[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        
        return prediction

def main():
    """Main function to train and save the CLV model"""
    print("🚀 Starting Customer Lifetime Value Model Training...")
    
    # Initialize trainer
    trainer = CLVModelTrainer()
    
    # Train the model
    trainer.train_model()
    
    # Save the model
    model_files = trainer.save_model()
    
    print("\n" + "="*50)
    print("MODEL TRAINING COMPLETE!")
    print("="*50)
    print("✅ Model trained successfully")
    print("✅ Model saved to disk")
    print("✅ Ready for Streamlit deployment")
    print("\nNext steps:")
    print("1. Run: streamlit run clv_streamlit_app.py")
    print("2. Open your browser to interact with the CLV predictor")
    
    return trainer

if __name__ == "__main__":
    trainer = main()
