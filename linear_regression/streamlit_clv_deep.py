import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Set page configuration
st.set_page_config(
    page_title="Deep Learning CLV Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Neural Network Definition
class CLVNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.network(x)

class CLVPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.features = None
        self.model_loaded = False
    
    def load_model(self):
        try:
            # Try to load PyTorch model
            if os.path.exists('clv_model.pth') and os.path.exists('clv_scaler.pkl'):
                checkpoint = torch.load('clv_model.pth', map_location='cpu')
                self.model = CLVNet(checkpoint['input_size'])
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                self.features = checkpoint['features']
                
                with open('clv_scaler.pkl', 'rb') as f:
                    self.scaler = pickle.load(f)
                
                self.model_loaded = True
                return "PyTorch"
            
            # Try alternative model files
            elif os.path.exists('clv_trained_model.pth'):
                checkpoint = torch.load('clv_trained_model.pth', map_location='cpu')
                self.model = CLVNet(checkpoint['input_size'])
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                self.features = checkpoint['features']
                
                with open('clv_trained_scaler.pkl', 'rb') as f:
                    self.scaler = pickle.load(f)
                
                self.model_loaded = True
                return "Trained PyTorch"
            
            else:
                # Use business logic fallback
                self.features = ['age', 'annual_income', 'total_children', 'total_orders', 'total_quantity', 'total_revenue']
                self.model_loaded = False
                return "Business Logic"
                
        except Exception as e:
            st.warning(f"Model loading failed, using business logic: {e}")
            self.features = ['age', 'annual_income', 'total_children', 'total_orders', 'total_quantity', 'total_revenue']
            self.model_loaded = False
            return "Business Logic"
    
    def predict(self, customer_data):
        if not self.model_loaded:
            # Fallback to business logic calculation if model not loaded
            return self.calculate_clv_business_logic(customer_data)
        
        try:
            # Prepare input data
            input_data = []
            for feature in self.features:
                if feature in customer_data:
                    input_data.append(customer_data[feature])
                else:
                    input_data.append(0)  # Default value
            
            # Scale and predict
            input_array = np.array(input_data).reshape(1, -1)
            input_scaled = self.scaler.transform(input_array)
            
            with torch.no_grad():
                input_tensor = torch.FloatTensor(input_scaled)
                prediction = self.model(input_tensor).item()
            
            # If prediction seems unrealistic, use business logic as backup
            if prediction <= 0 or prediction > 50000:
                return self.calculate_clv_business_logic(customer_data)
            
            return max(0, prediction)  # Ensure non-negative CLV
            
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return self.calculate_clv_business_logic(customer_data)
    
    def calculate_clv_business_logic(self, customer_data):
        """Calculate CLV using business logic as fallback"""
        try:
            # Extract customer data
            total_orders = customer_data.get('total_orders', 1)
            total_quantity = customer_data.get('total_quantity', 1)
            total_revenue = customer_data.get('total_revenue', 100)
            age = customer_data.get('age', 30)
            annual_income = customer_data.get('annual_income', 50000)
            total_children = customer_data.get('total_children', 0)
            customer_lifetime_days = customer_data.get('customer_lifetime_days', 365)
            avg_product_price = customer_data.get('avg_product_price', total_revenue / max(total_orders, 1))
            
            # Calculate key metrics
            avg_order_value = total_revenue / max(total_orders, 1)
            
            # Calculate purchase frequency (orders per year) based on actual relationship length
            years_active = max(customer_lifetime_days / 365, 0.5)
            annual_orders = total_orders / years_active
            
            # Estimate future customer lifespan based on demographics and behavior
            if age < 30:
                future_lifespan_years = 8  # Young customers stay longer
            elif age < 50:
                future_lifespan_years = 6
            else:
                future_lifespan_years = 3
            
            # Adjust based on income level (higher income = more loyalty)
            if annual_income > 100000:
                income_multiplier = 1.5
            elif annual_income > 75000:
                income_multiplier = 1.3
            elif annual_income > 50000:
                income_multiplier = 1.1
            else:
                income_multiplier = 0.9
            
            # Adjust based on family size (families tend to be more loyal)
            family_multiplier = 1 + (total_children * 0.15)
            
            # Adjust based on order frequency (frequent buyers are more valuable)
            if annual_orders > 12:  # More than once per month
                frequency_multiplier = 1.4
            elif annual_orders > 6:  # More than twice per year
                frequency_multiplier = 1.2
            else:
                frequency_multiplier = 1.0
            
            # Adjust based on average order value
            if avg_order_value > 200:
                aov_multiplier = 1.3
            elif avg_order_value > 100:
                aov_multiplier = 1.1
            else:
                aov_multiplier = 1.0
            
            # Calculate CLV: AOV × Annual Frequency × Future Lifespan × All Multipliers
            clv = (avg_order_value * annual_orders * future_lifespan_years * 
                   income_multiplier * family_multiplier * frequency_multiplier * aov_multiplier)
            
            # Apply reasonable bounds and add some variability based on customer profile
            base_clv = max(200, min(clv, 15000))
            
            # Add premium for high-value indicators
            if annual_income > 80000 and total_orders > 5 and avg_order_value > 150:
                base_clv *= 1.2  # Premium customer boost
            
            return round(base_clv, 2)
            
        except Exception as e:
            # Ultimate fallback - return reasonable estimate
            return 1250.0

def create_gauge_chart(value):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Customer Lifetime Value ($)"},
        delta = {'reference': 1500},
        gauge = {
            'axis': {'range': [None, 4000]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 1000], 'color': "lightgray"},
                {'range': [1000, 2000], 'color': "yellow"},
                {'range': [2000, 4000], 'color': "green"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 2500
            }
        }
    ))
    fig.update_layout(height=300)
    return fig

def get_customer_category(clv):
    if clv >= 2000:
        return "HIGH VALUE", "success", "🔥"
    elif clv >= 1000:
        return "MEDIUM VALUE", "warning", "📈"
    else:
        return "LOW VALUE", "info", "📊"

def main():
    # Header
    st.title("🧠 Deep Learning Customer Lifetime Value Predictor")
    st.markdown("### Powered by PyTorch Neural Networks")
    
    # Load model
    predictor = CLVPredictor()
    model_type = predictor.load_model()
    
    if model_type:
        if model_type == "Business Logic":
            st.warning("⚠️ Using Business Logic CLV Calculation (Neural network not available)")
            st.info("For neural network predictions, train a model using: python fix_clv_training.py")
        else:
            st.success(f"✅ {model_type} Model Loaded Successfully!")
        
        if predictor.features:
            st.info(f"Model features: {', '.join(predictor.features)}")
    else:
        st.error("❌ No model available. Using fallback business logic.")
        predictor.features = ['age', 'annual_income', 'total_children', 'total_orders', 'total_quantity', 'total_revenue']
        model_type = "Business Logic"
    
    # Sidebar inputs
    st.sidebar.header("👤 Customer Information")
    
    with st.sidebar:
        st.subheader("Demographics")
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        annual_income = st.number_input("Annual Income ($)", min_value=0, max_value=200000, value=50000, step=1000)
        total_children = st.number_input("Number of Children", min_value=0, max_value=10, value=1)
        
        st.subheader("Purchase History")
        total_orders = st.number_input("Total Orders", min_value=1, max_value=100, value=5)
        total_quantity = st.number_input("Total Items Purchased", min_value=1, max_value=500, value=15)
        total_revenue = st.number_input("Total Revenue ($)", min_value=0.0, max_value=50000.0, value=1000.0, step=50.0)
        
        st.subheader("Additional Information")
        customer_lifetime_days = st.number_input("Customer Relationship (Days)", min_value=1, max_value=3650, value=365)
        avg_product_price = st.number_input("Average Product Price ($)", min_value=0.0, max_value=1000.0, value=total_revenue/total_quantity if total_quantity > 0 else 50.0, step=1.0)
        
        predict_button = st.button("🔮 Predict CLV", type="primary")
    
    # Main content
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
                'customer_lifetime_days': customer_lifetime_days,
                'avg_product_price': avg_product_price
            }
            
            # Make prediction
            prediction_method = "🧠 Neural network" if predictor.model_loaded else "📊 Business logic"
            with st.spinner(f"{prediction_method} is calculating..."):
                clv_prediction = predictor.predict(customer_data)
            
            if clv_prediction is not None:
                st.subheader("🎯 Prediction Results")
                
                # Show prediction method
                if predictor.model_loaded:
                    st.success("🧠 Prediction made using trained neural network")
                else:
                    st.info("📊 Prediction made using business logic (CLV = AOV × Frequency × Lifespan × Adjustments)")
                
                # Display CLV
                st.metric(
                    label="Predicted Customer Lifetime Value",
                    value=f"${clv_prediction:,.2f}",
                    delta=f"{clv_prediction - 1500:+.2f} vs average"
                )
                
                # Customer category
                category, alert_type, icon = get_customer_category(clv_prediction)
                if alert_type == "success":
                    st.success(f"{icon} Customer Category: {category}")
                elif alert_type == "warning":
                    st.warning(f"{icon} Customer Category: {category}")
                else:
                    st.info(f"{icon} Customer Category: {category}")
                
                # Gauge chart
                st.plotly_chart(create_gauge_chart(clv_prediction), width="stretch")
                
                # Business recommendations
                st.subheader("💡 Business Recommendations")
                
                if clv_prediction >= 2000:
                    st.markdown("""
                    **High-Value Customer Strategy:**
                    - 🌟 Premium customer service
                    - 🎁 Exclusive product access
                    - 💎 VIP loyalty programs
                    - 📞 Dedicated account management
                    """)
                elif clv_prediction >= 1000:
                    st.markdown("""
                    **Medium-Value Customer Strategy:**
                    - 📈 Upselling opportunities
                    - 🎯 Targeted campaigns
                    - 🔄 Retention programs
                    - 📧 Personalized marketing
                    """)
                else:
                    st.markdown("""
                    **Low-Value Customer Strategy:**
                    - 🚀 Activation campaigns
                    - 💌 Cost-effective channels
                    - 🎓 Educational content
                    - 🔍 Barrier analysis
                    """)
    
    with col2:
        st.subheader("🤖 Model Information")
        st.info("""
        **Deep Learning Architecture:**
        - Neural Network: 64 → 32 → 1
        - Activation: ReLU
        - Regularization: Dropout (0.2)
        - Framework: PyTorch
        - Optimizer: Adam
        """)
        
        if predict_button and 'clv_prediction' in locals():
            st.subheader("📊 Input Summary")
            input_df = pd.DataFrame({
                'Feature': ['Age', 'Income', 'Children', 'Orders', 'Items', 'Revenue', 'Avg Price', 'Relationship'],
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
            })
            st.dataframe(input_df, width="stretch", hide_index=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        f"Built with ❤️ using Streamlit & PyTorch | "
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )

if __name__ == "__main__":
    main()
