"""
Simple Deep Learning CLV Training Script - Debug Version
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

print("🚀 Starting Deep Learning CLV Model Training")
print("=" * 50)

# Test PyTorch
print(f"PyTorch version: {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load data
print("\n📂 Loading data...")
try:
    df = pd.read_csv('../aggregation/customer_aggregated.csv')
    print(f"✅ Data loaded: {len(df)} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit(1)

# Create CLV target if not exists
print("\n🎯 Creating target variable...")
if 'customer_lifetime_value' not in df.columns:
    df['avg_order_value'] = df['total_revenue'] / df['total_orders']
    df['purchase_frequency'] = df['total_orders'] / df['customer_lifetime_days'] * 365
    df['customer_lifetime_value'] = (
        df['avg_order_value'] * 
        df['purchase_frequency'] * 
        (df['customer_lifetime_days'] / 365)
    )
    print("✅ CLV calculated from existing features")

# Handle missing values
df = df.fillna(df.median(numeric_only=True))
print("✅ Missing values handled")

# Select features
feature_columns = [
    'age', 'annual_income', 'total_children', 'total_orders',
    'total_quantity', 'total_revenue', 'avg_product_price',
    'customer_lifetime_days'
]

categorical_columns = ['marital_status', 'gender', 'homeowner', 'education']
label_encoders = {}

# Encode categorical variables
print("\n🔄 Encoding categorical variables...")
for col in categorical_columns:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        feature_columns.append(f'{col}_encoded')
        print(f"✅ Encoded {col}")

# Filter available features
feature_columns = [col for col in feature_columns if col in df.columns]
print(f"📊 Final features: {feature_columns}")

# Prepare data
X = df[feature_columns].copy()
y = df['customer_lifetime_value'].copy()
print(f"✅ Feature matrix: {X.shape}")
print(f"✅ Target vector: {y.shape}")

# Simple Neural Network
class SimpleNet(nn.Module):
    def __init__(self, input_size):
        super(SimpleNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.net(x)

# Split data
print("\n📊 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Scale features
print("⚖️ Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features scaled")

# Convert to tensors
print("🔄 Converting to tensors...")
X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
y_train_tensor = torch.FloatTensor(y_train.values.reshape(-1, 1)).to(device)
X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
y_test_tensor = torch.FloatTensor(y_test.values.reshape(-1, 1)).to(device)
print("✅ Tensors created")

# Initialize model
print("\n🧠 Initializing model...")
model = SimpleNet(X_train_scaled.shape[1]).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
print("✅ Model initialized")

# Training
print("\n🏋️ Training model...")
epochs = 100
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_tensor)
            test_loss = criterion(test_outputs, y_test_tensor)
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {loss.item():.4f}, Test Loss: {test_loss.item():.4f}")

# Final evaluation
print("\n📈 Final evaluation...")
model.eval()
with torch.no_grad():
    y_pred = model(X_test_tensor).cpu().numpy().flatten()

y_test_np = y_test.values
r2 = r2_score(y_test_np, y_pred)
mse = mean_squared_error(y_test_np, y_pred)
mae = mean_absolute_error(y_test_np, y_pred)

print(f"🎯 Performance Metrics:")
print(f"   R² Score: {r2:.4f}")
print(f"   MSE: {mse:.2f}")
print(f"   MAE: {mae:.2f}")
print(f"   RMSE: {np.sqrt(mse):.2f}")

# Save model
print("\n💾 Saving model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'input_size': X_train_scaled.shape[1],
    'scaler': scaler,
    'label_encoders': label_encoders,
    'feature_columns': feature_columns
}, 'simple_clv_model.pth')

print("✅ Model saved as 'simple_clv_model.pth'")
print("\n🎉 Training Complete!")
