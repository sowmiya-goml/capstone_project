"""
Customer Lifetime Value (CLV) Prediction App
A Streamlit web application for predicting customer lifetime value using a trained machine learning model
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime, date
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="CLV Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

class CLVPredictor:
    def __init__(self, model_dir="models"):
        """Initialize the CLV predictor with loaded models"""
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.metadata = None
        self.load_models()
    
    def load_models(self):
        """Load the trained model, scaler, and metadata"""
        try:
            # Load model
            model_path = os.path.join(self.model_dir, "clv_model.pkl")
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            # Load scaler
            scaler_path = os.path.join(self.model_dir, "clv_scaler.pkl")
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            # Load metadata
            metadata_path = os.path.join(self.model_dir, "clv_metadata.pkl")
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
                
            return True
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return False
    
    def predict_clv(self, customer_data):
        """Predict CLV for a customer"""
        # Convert to DataFrame
        if isinstance(customer_data, dict):
            customer_df = pd.DataFrame([customer_data])
        else:
            customer_df = customer_data.copy()
        
        # Ensure all feature columns are present
        feature_columns = self.metadata['feature_columns']
        for col in feature_columns:
            if col not in customer_df.columns:
                customer_df[col] = 0
        
        # Select and order features
        X = customer_df[feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        
        return max(0, prediction)  # Ensure non-negative CLV
    
    def classify_customer_value(self, clv):
        """Classify customer based on CLV"""
        if clv >= 2500:
            return "🔥 HIGH VALUE", "success"
        elif clv >= 1500:
            return "📈 MEDIUM VALUE", "warning"
        else:
            return "📊 LOW VALUE", "info"

def create_sidebar_inputs():
    """Create sidebar inputs for customer data"""
    st.sidebar.header("🎯 Customer Profile")
    
    # Basic Demographics
    st.sidebar.subheader("Demographics")
    age = st.sidebar.slider("Age", min_value=18, max_value=80, value=35, step=1)
    annual_income = st.sidebar.number_input("Annual Income ($)", min_value=20000, max_value=200000, value=60000, step=5000)
    total_children = st.sidebar.selectbox("Number of Children", options=[0, 1, 2, 3, 4, 5], index=1)
    
    # Marital Status
    marital_status = st.sidebar.selectbox("Marital Status", options=["Single", "Married"], index=1)
    marital_status_encoded = 1 if marital_status == "Married" else 0
    
    # Gender
    gender = st.sidebar.selectbox("Gender", options=["Male", "Female"], index=0)
    gender_encoded = 1 if gender == "Male" else 0
    
    # Homeowner
    homeowner = st.sidebar.selectbox("Homeowner", options=["Yes", "No"], index=0)
    homeowner_encoded = 1 if homeowner == "Yes" else 0
    
    # Education Level
    education_options = ["High School", "Partial High School", "Partial College", "Bachelors", "Graduate Degree"]
    education_mapping = {
        "High School": 0,
        "Partial High School": 1,
        "Partial College": 2,
        "Bachelors": 3,
        "Graduate Degree": 4
    }
    education = st.sidebar.selectbox("Education Level", options=education_options, index=3)
    education_encoded = education_mapping[education]
    
    # Purchase Behavior
    st.sidebar.subheader("Purchase Behavior")
    total_orders = st.sidebar.slider("Total Orders", min_value=1, max_value=50, value=10, step=1)
    total_quantity_purchased = st.sidebar.slider("Total Quantity Purchased", min_value=1, max_value=200, value=30, step=1)
    avg_product_price = st.sidebar.number_input("Average Product Price ($)", min_value=5.0, max_value=500.0, value=50.0, step=5.0)
    customer_lifetime_days = st.sidebar.slider("Customer Lifetime (Days)", min_value=30, max_value=2000, value=365, step=30)
    
    # Compile customer data
    customer_data = {
        'age': age,
        'annual_income': annual_income,
        'total_children': total_children,
        'total_orders': total_orders,
        'total_quantity_purchased': total_quantity_purchased,
        'avg_product_price': avg_product_price,
        'customer_lifetime_days': customer_lifetime_days,
        'marital_status_encoded': marital_status_encoded,
        'gender_encoded': gender_encoded,
        'homeowner_encoded': homeowner_encoded,
        'education_level_encoded': education_encoded
    }
    
    return customer_data

def create_clv_visualization(clv, customer_data):
    """Create visualizations for CLV analysis"""
    
    # CLV Gauge Chart
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = clv,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Customer Lifetime Value"},
        delta = {'reference': 1500},
        gauge = {
            'axis': {'range': [None, 5000]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 1500], 'color': "lightgray"},
                {'range': [1500, 2500], 'color': "yellow"},
                {'range': [2500, 5000], 'color': "green"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 2500
            }
        }
    ))
    fig_gauge.update_layout(height=400)
    
    # Customer Profile Radar Chart
    categories = ['Income Level', 'Purchase Frequency', 'Quantity per Order', 'Price Preference', 'Loyalty']
    
    # Normalize values for radar chart (0-1 scale)
    income_norm = min(customer_data['annual_income'] / 100000, 1)
    orders_norm = min(customer_data['total_orders'] / 25, 1)
    quantity_norm = min(customer_data['total_quantity_purchased'] / 100, 1)
    price_norm = min(customer_data['avg_product_price'] / 200, 1)
    loyalty_norm = min(customer_data['customer_lifetime_days'] / 1000, 1)
    
    values = [income_norm, orders_norm, quantity_norm, price_norm, loyalty_norm]
    
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Customer Profile'
    ))
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title="Customer Profile Analysis",
        height=400
    )
    
    return fig_gauge, fig_radar

def display_feature_importance(metadata):
    """Display feature importance from the model"""
    if 'metrics' in metadata and 'feature_columns' in metadata:
        st.subheader("🔍 Model Insights")
        
        # Model performance metrics
        metrics = metadata['metrics']
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Model Accuracy (R²)", f"{metrics['test_r2']:.3f}")
        with col2:
            st.metric("Mean Absolute Error", f"${metrics['test_mae']:.2f}")
        with col3:
            st.metric("Training Date", metrics['training_date'].split()[0])

def main():
    """Main Streamlit application"""
    
    # Title and description
    st.title("💰 Customer Lifetime Value Predictor")
    st.markdown("""
    **Predict customer lifetime value using advanced machine learning algorithms**
    
    This application uses a trained Linear Regression model to estimate how much revenue 
    a customer will generate over their entire relationship with your business.
    """)
    
    # Initialize predictor
    predictor = CLVPredictor()
    
    if predictor.model is None:
        st.error("""
        🚨 **Models not found!** 
        
        Please train the model first by running:
        ```bash
        python clv_model_training.py
        ```
        """)
        return
    
    # Create layout
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📊 Prediction Result")
        
        # Get customer inputs from sidebar
        customer_data = create_sidebar_inputs()
        
        # Predict CLV
        if st.button("🔮 Predict CLV", type="primary"):
            clv = predictor.predict_clv(customer_data)
            classification, alert_type = predictor.classify_customer_value(clv)
            
            # Display prediction
            st.success(f"**Predicted CLV: ${clv:.2f}**")
            
            if alert_type == "success":
                st.success(f"**{classification}**")
            elif alert_type == "warning":
                st.warning(f"**{classification}**")
            else:
                st.info(f"**{classification}**")
            
            # Store in session state for visualization
            st.session_state['clv'] = clv
            st.session_state['customer_data'] = customer_data
            st.session_state['classification'] = classification
    
    with col2:
        if 'clv' in st.session_state:
            st.subheader("📈 CLV Analysis")
            
            # Create visualizations
            fig_gauge, fig_radar = create_clv_visualization(
                st.session_state['clv'], 
                st.session_state['customer_data']
            )
            
            # Display charts
            tab1, tab2 = st.tabs(["CLV Gauge", "Customer Profile"])
            
            with tab1:
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            with tab2:
                st.plotly_chart(fig_radar, use_container_width=True)
    
    # Model insights section
    with st.expander("🔍 Model Information"):
        display_feature_importance(predictor.metadata)
        
        st.subheader("Feature Definitions")
        feature_definitions = {
            "age": "Customer's age in years",
            "annual_income": "Customer's annual income in USD",
            "total_children": "Number of children the customer has",
            "total_orders": "Total number of orders placed by the customer",
            "total_quantity_purchased": "Total quantity of items purchased",
            "avg_product_price": "Average price of products purchased",
            "customer_lifetime_days": "Number of days as a customer",
            "marital_status_encoded": "Marital status (0=Single, 1=Married)",
            "gender_encoded": "Gender (0=Female, 1=Male)",
            "homeowner_encoded": "Homeowner status (0=No, 1=Yes)",
            "education_level_encoded": "Education level (0-4, higher is more education)"
        }
        
        for feature, definition in feature_definitions.items():
            st.write(f"**{feature}**: {definition}")
    
    # Business recommendations
    if 'classification' in st.session_state:
        st.subheader("💡 Business Recommendations")
        
        if "HIGH VALUE" in st.session_state['classification']:
            st.success("""
            **High Value Customer Strategy:**
            - Provide premium customer service and personalized attention
            - Offer exclusive products and early access to new releases
            - Implement a VIP loyalty program with special benefits
            - Assign a dedicated account manager
            """)
        elif "MEDIUM VALUE" in st.session_state['classification']:
            st.warning("""
            **Medium Value Customer Growth Strategy:**
            - Implement targeted upselling and cross-selling campaigns
            - Offer bundle deals and volume discounts
            - Send personalized product recommendations
            - Encourage referrals with incentive programs
            """)
        else:
            st.info("""
            **Low Value Customer Retention Strategy:**
            - Focus on cost-effective retention methods
            - Offer value-oriented products and promotions
            - Implement automated email marketing campaigns
            - Monitor for early churn signals
            """)

if __name__ == "__main__":
    main()
