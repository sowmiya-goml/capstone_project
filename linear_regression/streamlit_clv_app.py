"""
Streamlit UI for Deep Learning Customer Lifetime Value Prediction
This app loads the trained PyTorch model and provides an interactive interface for CLV prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(
    page_title="🎯 Deep Learning CLV Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

class CLVNeuralNetwork(nn.Module):
    """Deep Neural Network for CLV Prediction - Same as training script"""
    def __init__(self, input_size, hidden_sizes=[128, 64, 32], dropout_rate=0.3):
        super(CLVNeuralNetwork, self).__init__()
        
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        layers.append(nn.ReLU())
        layers.append(nn.BatchNorm1d(hidden_sizes[0]))
        layers.append(nn.Dropout(dropout_rate))
        
        # Hidden layers
        for i in range(len(hidden_sizes) - 1):
            layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_sizes[i + 1]))
            layers.append(nn.Dropout(dropout_rate))
        
        # Output layer
        layers.append(nn.Linear(hidden_sizes[-1], 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

class DeepLearningCLVPredictor:
    """CLV Predictor class for Streamlit"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_columns = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_loaded = False
    
    def load_model(self, model_path='clv_deep_learning_model.pth', scaler_path='clv_scaler.pkl',
                   encoders_path='clv_label_encoders.pkl', features_path='clv_features.pkl'):
        """Load the trained model and preprocessing objects"""
        try:
            # Load model
            checkpoint = torch.load(model_path, map_location=self.device)
            input_size = checkpoint['input_size']
            model_arch = checkpoint['model_architecture']
            
            self.model = CLVNeuralNetwork(
                input_size=input_size,
                hidden_sizes=model_arch['hidden_sizes'],
                dropout_rate=model_arch['dropout_rate']
            )
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            # Load scaler
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            # Load label encoders
            with open(encoders_path, 'rb') as f:
                self.label_encoders = pickle.load(f)
            
            # Load feature columns
            with open(features_path, 'rb') as f:
                self.feature_columns = pickle.load(f)
            
            self.model_loaded = True
            return True
            
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def predict(self, customer_data):
        """Make prediction for customer data"""
        if not self.model_loaded:
            return None
        
        try:
            # Create DataFrame from input
            df = pd.DataFrame([customer_data])
            
            # Encode categorical variables
            for col, encoder in self.label_encoders.items():
                if col in df.columns:
                    df[f'{col}_encoded'] = encoder.transform(df[col].astype(str))
            
            # Select and scale features
            X = df[self.feature_columns].values
            X_scaled = self.scaler.transform(X)
            
            # Make prediction
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled).to(self.device)
                prediction = self.model(X_tensor).cpu().numpy().flatten()
            
            return prediction[0]
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")
            return None

@st.cache_resource
def load_clv_model():
    """Load the CLV model with caching"""
    predictor = DeepLearningCLVPredictor()
    success = predictor.load_model()
    return predictor if success else None

def get_customer_value_category(clv_value):
    """Categorize customer based on CLV value"""
    if clv_value >= 2000:
        return "🔥 HIGH VALUE", "success"
    elif clv_value >= 1000:
        return "📈 MEDIUM VALUE", "warning"
    else:
        return "📊 LOW VALUE", "info"

def create_clv_gauge(clv_value):
    """Create a gauge chart for CLV value"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = clv_value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Customer Lifetime Value ($)"},
        delta = {'reference': 1500},
        gauge = {
            'axis': {'range': [None, 4000]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 1000], 'color': "lightgray"},
                {'range': [1000, 2000], 'color': "gray"},
                {'range': [2000, 4000], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 2500
            }
        }
    ))
    
    fig.update_layout(height=400)
    return fig

def main():
    """Main Streamlit app"""
    
    # Header
    st.title("🎯 Deep Learning Customer Lifetime Value Predictor")
    st.markdown("### Powered by PyTorch Neural Networks 🧠")
    
    # Load model
    predictor = load_clv_model()
    
    if predictor is None:
        st.error("❌ Could not load the trained model. Please ensure all model files are present.")
        st.info("Required files: clv_deep_learning_model.pth, clv_scaler.pkl, clv_label_encoders.pkl, clv_features.pkl")
        return
    
    st.success("✅ Deep Learning Model Loaded Successfully!")
    
    # Sidebar for inputs
    st.sidebar.header("📝 Customer Information")
    st.sidebar.markdown("Enter customer details below:")
    
    # Customer input form
    with st.sidebar.form("customer_form"):
        st.subheader("Demographics")
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        annual_income = st.number_input("Annual Income ($)", min_value=0, max_value=200000, value=50000, step=1000)
        total_children = st.number_input("Number of Children", min_value=0, max_value=10, value=1, step=1)
        
        st.subheader("Purchase Behavior")
        total_orders = st.number_input("Total Orders", min_value=1, max_value=100, value=5, step=1)
        total_quantity = st.number_input("Total Items Purchased", min_value=1, max_value=500, value=15, step=1)
        total_revenue = st.number_input("Total Revenue ($)", min_value=0.0, max_value=50000.0, value=1000.0, step=50.0)
        avg_product_price = st.number_input("Average Product Price ($)", min_value=0.0, max_value=1000.0, value=50.0, step=1.0)
        customer_lifetime_days = st.number_input("Customer Lifetime (Days)", min_value=1, max_value=3650, value=365, step=1)
        
        st.subheader("Personal Details")
        marital_status = st.selectbox("Marital Status", options=["M", "S"], format_func=lambda x: "Married" if x == "M" else "Single")
        gender = st.selectbox("Gender", options=["M", "F"], format_func=lambda x: "Male" if x == "M" else "Female")
        homeowner = st.selectbox("Homeowner", options=["Y", "N"], format_func=lambda x: "Yes" if x == "Y" else "No")
        education = st.selectbox("Education Level", options=[
            "High School", "Partial High School", "Partial College", "Bachelors", "Graduate Degree"
        ])
        
        # Submit button
        predict_button = st.form_submit_button("🔮 Predict CLV", type="primary")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if predict_button:
            # Prepare customer data
            customer_data = {
                'age': age,
                'annual_income': annual_income,
                'total_children': total_children,
                'total_orders': total_orders,
                'total_quantity': total_quantity,
                'total_revenue': total_revenue,
                'avg_product_price': avg_product_price,
                'customer_lifetime_days': customer_lifetime_days,
                'marital_status': marital_status,
                'gender': gender,
                'homeowner': homeowner,
                'education': education
            }
            
            # Make prediction
            with st.spinner("🧠 Deep Learning Model is thinking..."):
                clv_prediction = predictor.predict(customer_data)
            
            if clv_prediction is not None:
                # Display results
                st.subheader("🎯 Prediction Results")
                
                # CLV Value
                st.metric(
                    label="Predicted Customer Lifetime Value",
                    value=f"${clv_prediction:,.2f}",
                    delta=f"{clv_prediction - 1500:+.2f} vs average"
                )
                
                # Customer category
                category, alert_type = get_customer_value_category(clv_prediction)
                if alert_type == "success":
                    st.success(f"Customer Category: {category}")
                elif alert_type == "warning":
                    st.warning(f"Customer Category: {category}")
                else:
                    st.info(f"Customer Category: {category}")
                
                # Gauge chart
                st.plotly_chart(create_clv_gauge(clv_prediction), use_container_width=True)
                
                # Business insights
                st.subheader("💡 Business Insights")
                
                if clv_prediction >= 2000:
                    st.markdown("""
                    **High-Value Customer Strategy:**
                    - 🌟 Prioritize premium customer service
                    - 🎁 Offer exclusive products and early access
                    - 💎 Implement VIP loyalty programs
                    - 📞 Assign dedicated account managers
                    """)
                elif clv_prediction >= 1000:
                    st.markdown("""
                    **Medium-Value Customer Strategy:**
                    - 📈 Focus on upselling and cross-selling
                    - 🎯 Implement targeted marketing campaigns
                    - 🔄 Encourage repeat purchases with incentives
                    - 📧 Personalized email marketing
                    """)
                else:
                    st.markdown("""
                    **Low-Value Customer Strategy:**
                    - 🚀 Focus on activation and engagement
                    - 💌 Cost-effective marketing channels
                    - 🎓 Educational content to increase value
                    - 🔍 Analyze barriers to higher spending
                    """)
            else:
                st.error("❌ Could not make prediction. Please check your inputs.")
    
    with col2:
        # Model information
        st.subheader("🤖 Model Information")
        st.info("""
        **Deep Learning Architecture:**
        - Neural Network with 3 hidden layers
        - 128 → 64 → 32 neurons
        - Batch normalization & dropout
        - ReLU activation functions
        - Trained on AdventureWorks data
        """)
        
        # Statistics
        if predict_button and 'clv_prediction' in locals() and clv_prediction is not None:
            st.subheader("📊 Customer Profile")
            
            # Create a summary dataframe
            profile_data = {
                'Metric': ['Age', 'Income', 'Children', 'Orders', 'Items', 'Revenue', 'Avg Price', 'Lifetime'],
                'Value': [
                    f"{age} years",
                    f"${annual_income:,}",
                    f"{total_children}",
                    f"{total_orders}",
                    f"{total_quantity}",
                    f"${total_revenue:,.2f}",
                    f"${avg_product_price:.2f}",
                    f"{customer_lifetime_days} days"
                ]
            }
            
            profile_df = pd.DataFrame(profile_data)
            st.dataframe(profile_df, use_container_width=True, hide_index=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using Streamlit & PyTorch | "
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )

if __name__ == "__main__":
    main()
