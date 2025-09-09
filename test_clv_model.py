"""
Test script to verify the CLV model works correctly
"""

import pickle
import pandas as pd
import numpy as np

def test_clv_model():
    """Test the saved CLV model"""
    print("🧪 Testing CLV Model...")
    
    # Load the saved models
    try:
        with open('models/clv_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('models/clv_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('models/clv_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        print("✅ Models loaded successfully!")
        
        # Display model information
        print(f"\n📊 Model Performance:")
        print(f"   R² Score: {metadata['metrics']['test_r2']:.4f}")
        print(f"   MAE: ${metadata['metrics']['test_mae']:.2f}")
        print(f"   Training Date: {metadata['metrics']['training_date']}")
        
        # Test prediction with sample data
        print(f"\n🎯 Testing Prediction...")
        
        sample_customer = {
            'age': 35,
            'annual_income': 75000,
            'total_children': 2,
            'total_orders': 15,
            'total_quantity_purchased': 45,
            'avg_product_price': 65.50,
            'customer_lifetime_days': 500,
            'marital_status_encoded': 1,  # Married
            'gender_encoded': 1,          # Male
            'homeowner_encoded': 1,       # Yes
            'education_level_encoded': 3  # Bachelors
        }
        
        # Create DataFrame
        customer_df = pd.DataFrame([sample_customer])
        
        # Make prediction
        X = customer_df[metadata['feature_columns']]
        X_scaled = scaler.transform(X)
        clv_prediction = model.predict(X_scaled)[0]
        
        print(f"   Sample Customer CLV: ${clv_prediction:.2f}")
        
        # Classify customer
        if clv_prediction >= 2500:
            classification = "🔥 HIGH VALUE"
        elif clv_prediction >= 1500:
            classification = "📈 MEDIUM VALUE"
        else:
            classification = "📊 LOW VALUE"
        
        print(f"   Customer Classification: {classification}")
        
        print(f"\n✅ Model test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error testing model: {str(e)}")
        return False

if __name__ == "__main__":
    test_clv_model()
