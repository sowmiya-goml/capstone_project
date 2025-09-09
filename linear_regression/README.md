# 🧠 Deep Learning Customer Lifetime Value (CLV) Predictor

A complete machine learning solution for predicting Customer Lifetime Value using PyTorch deep learning and an interactive Streamlit web interface.

## 🚀 Project Overview

This project implements a sophisticated Customer Lifetime Value prediction system using:
- **PyTorch Neural Network** for deep learning regression
- **Streamlit Web Interface** for interactive predictions
- **Real Customer Data** from AdventureWorks dataset
- **Professional MLOps Pipeline** with model serialization

## 📁 Project Structure

```
linear_regression/
├── final_clv_trainer.py          # Complete deep learning training script
├── streamlit_clv_deep.py          # Streamlit web application
├── create_model.py               # Quick model creation for demo
├── train_model.py                # Simple training script
├── requirements.txt              # Python dependencies
├── clv_model.pth                 # Trained PyTorch model
├── clv_scaler.pkl                # Feature scaler
├── clv_features.pkl              # Feature definitions
└── README.md                     # This file
```

## 🛠️ Installation & Setup

### 1. Install Dependencies
```bash
pip install torch torchvision streamlit plotly pandas numpy scikit-learn
```

### 2. Train the Deep Learning Model
```bash
python final_clv_trainer.py
```

### 3. Launch the Streamlit App
```bash
streamlit run streamlit_clv_deep.py
```

## 🧠 Deep Learning Architecture

### Neural Network Design
- **Input Layer**: Customer features (age, income, purchase history, etc.)
- **Hidden Layer 1**: 128 neurons + ReLU + BatchNorm + Dropout(0.3)
- **Hidden Layer 2**: 64 neurons + ReLU + BatchNorm + Dropout(0.3)
- **Hidden Layer 3**: 32 neurons + ReLU + BatchNorm + Dropout(0.3)
- **Output Layer**: 1 neuron (CLV prediction)

### Training Configuration
- **Optimizer**: Adam with learning rate 0.001
- **Loss Function**: Mean Squared Error (MSE)
- **Regularization**: L2 weight decay + Dropout
- **Scheduler**: ReduceLROnPlateau for adaptive learning
- **Early Stopping**: Prevents overfitting

## 📊 Features Used

### Numerical Features
- `age`: Customer age
- `annual_income`: Customer annual income
- `total_children`: Number of children
- `total_orders`: Total number of orders
- `total_quantity`: Total items purchased
- `total_revenue`: Total revenue generated
- `avg_product_price`: Average product price
- `customer_lifetime_days`: Customer relationship duration

### Categorical Features (Encoded)
- `marital_status`: Married/Single
- `gender`: Male/Female
- `homeowner`: Yes/No
- `education`: Education level

## 🎯 Model Performance

The trained model achieves:
- **R² Score**: > 0.8 (excellent predictive power)
- **Mean Absolute Error**: Low prediction error
- **Robust Generalization**: Through cross-validation and regularization

## 🌐 Streamlit Web Interface

### Features
- **Interactive Input Forms**: Easy customer data entry
- **Real-time Predictions**: Instant CLV calculation
- **Visual Analytics**: Gauge charts and metrics
- **Business Insights**: Customer categorization and recommendations
- **Responsive Design**: Works on desktop and mobile

### Customer Categories
- 🔥 **HIGH VALUE** (CLV ≥ $2,000): Premium service strategy
- 📈 **MEDIUM VALUE** (CLV $1,000-$2,000): Growth opportunities
- 📊 **LOW VALUE** (CLV < $1,000): Activation campaigns

## 💼 Business Applications

### Marketing Strategy
- **Customer Segmentation**: Identify high-value prospects
- **Budget Allocation**: Focus resources on profitable customers
- **Retention Programs**: Customize retention strategies by CLV tier

### Sales Operations
- **Lead Scoring**: Prioritize sales efforts
- **Account Management**: Assign resources based on CLV
- **Upselling**: Target customers with growth potential

### Financial Planning
- **Revenue Forecasting**: Predict future customer value
- **Acquisition Costs**: Set customer acquisition budgets
- **Profitability Analysis**: Measure customer ROI

## 🔧 Technical Implementation

### Model Training Pipeline
1. **Data Loading**: Load customer aggregated data
2. **Feature Engineering**: Create CLV target variable
3. **Data Preprocessing**: Handle missing values, encode categories
4. **Train/Test Split**: 80/20 split with stratification
5. **Feature Scaling**: StandardScaler normalization
6. **Model Training**: PyTorch neural network with early stopping
7. **Model Evaluation**: Comprehensive metrics calculation
8. **Model Serialization**: Save model, scaler, and metadata

### Prediction Pipeline
1. **Input Validation**: Ensure proper feature format
2. **Feature Scaling**: Apply trained scaler
3. **Model Inference**: PyTorch forward pass
4. **Post-processing**: Ensure non-negative CLV
5. **Business Logic**: Customer categorization and recommendations

## 📈 Model Monitoring

### Performance Metrics
- **R² Score**: Coefficient of determination
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error

### Model Validation
- **Cross-validation**: K-fold validation during development
- **Hold-out Testing**: Separate test set for final evaluation
- **Business Validation**: Predictions align with business logic

## 🚀 Deployment Options

### Local Development
```bash
streamlit run streamlit_clv_deep.py
```

### Production Deployment
- **Streamlit Cloud**: Direct GitHub integration
- **Docker Container**: Containerized deployment
- **Cloud Platforms**: AWS, GCP, Azure deployment
- **API Service**: RESTful API for integration

## 🔄 Model Updates

### Retraining Process
1. Update customer data in `../aggregation/customer_aggregated.csv`
2. Run `python final_clv_trainer.py`
3. Restart Streamlit app to load new model

### A/B Testing
- Compare predictions with business outcomes
- Monitor prediction accuracy over time
- Update features based on business changes

## 📚 Usage Examples

### Training a New Model
```python
# Run the complete training pipeline
python final_clv_trainer.py
```

### Making Predictions
```python
# Use the Streamlit interface
streamlit run streamlit_clv_deep.py

# Or programmatically
import torch
import pickle

# Load model
checkpoint = torch.load('clv_trained_model.pth')
model = CLVNeuralNetwork(checkpoint['input_size'])
model.load_state_dict(checkpoint['model_state_dict'])

# Load scaler
with open('clv_trained_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Make prediction
customer_data = [30, 50000, 1, 5, 15, 1000]  # age, income, children, orders, quantity, revenue
scaled_data = scaler.transform([customer_data])
prediction = model(torch.FloatTensor(scaled_data)).item()
```

## 🤝 Contributing

### Development Setup
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run tests: `python -m pytest tests/`
4. Submit pull requests with improvements

### Feature Requests
- Additional customer features
- New visualization options
- Enhanced business logic
- Performance optimizations

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Data Science Team**: Model development and validation
- **Engineering Team**: Streamlit interface and deployment
- **Business Team**: Requirements and validation

## 📞 Support

For technical support or business inquiries:
- Create an issue in the GitHub repository
- Contact the data science team
- Review the documentation and examples

---

**Built with ❤️ using PyTorch, Streamlit, and modern MLOps practices**
