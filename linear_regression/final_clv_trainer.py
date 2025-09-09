"""
Complete Deep Learning CLV Training Script
This script trains a PyTorch neural network on real customer data for CLV prediction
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
import warnings
warnings.filterwarnings('ignore')

print("🚀 Starting Deep Learning CLV Model Training")
print("=" * 50)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load and prepare data
print("\n📂 Loading customer data...")
try:
    df = pd.read_csv('../aggregation/customer_aggregated.csv')
    print(f"✅ Data loaded: {len(df)} customers, {len(df.columns)} features")
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit(1)

# Create CLV target variable
print("\n🎯 Creating Customer Lifetime Value target...")
if 'customer_lifetime_value' not in df.columns:
    # Calculate CLV: (Total Revenue / Total Orders) * Total Orders * (Customer Lifetime / 365)
    df['avg_order_value'] = df['total_revenue'] / df['total_orders']
    df['purchase_frequency'] = df['total_orders'] / (df['customer_lifetime_days'] / 365)
    df['customer_lifetime_value'] = df['avg_order_value'] * df['purchase_frequency'] * (df['customer_lifetime_days'] / 365)
    print("✅ CLV calculated from purchase behavior")
else:
    print("✅ CLV already exists in dataset")

# Handle missing values
df = df.fillna(df.median(numeric_only=True))
print("✅ Missing values handled with median imputation")

# Feature selection and encoding
print("\n🔧 Preparing features...")
numerical_features = [
    'age', 'annual_income', 'total_children', 'total_orders',
    'total_quantity', 'total_revenue', 'avg_product_price',
    'customer_lifetime_days'
]

categorical_features = ['marital_status', 'gender', 'homeowner', 'education']
label_encoders = {}

# Encode categorical variables
feature_columns = []
for col in numerical_features:
    if col in df.columns:
        feature_columns.append(col)

for col in categorical_features:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        feature_columns.append(f'{col}_encoded')

print(f"✅ Features prepared: {feature_columns}")

# Prepare training data
X = df[feature_columns].copy()
y = df['customer_lifetime_value'].copy()

print(f"📊 Training data shape: X={X.shape}, y={y.shape}")
print(f"📊 CLV statistics: min=${y.min():.2f}, max=${y.max():.2f}, mean=${y.mean():.2f}")

# Neural Network Architecture
class CLVNeuralNetwork(nn.Module):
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

# Split data
print("\n📊 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=None
)
print(f"✅ Train set: {X_train.shape[0]} samples")
print(f"✅ Test set: {X_test.shape[0]} samples")

# Scale features
print("\n⚖️ Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features normalized with StandardScaler")

# Convert to PyTorch tensors
print("\n🔄 Converting to PyTorch tensors...")
X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
y_train_tensor = torch.FloatTensor(y_train.values.reshape(-1, 1)).to(device)
X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
y_test_tensor = torch.FloatTensor(y_test.values.reshape(-1, 1)).to(device)
print("✅ Tensors created and moved to device")

# Initialize model
print("\n🧠 Initializing neural network...")
input_size = X_train_scaled.shape[1]
model = CLVNeuralNetwork(input_size, hidden_sizes=[128, 64, 32], dropout_rate=0.3).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

print(f"✅ Model initialized with {sum(p.numel() for p in model.parameters())} parameters")

# Training loop
print("\n🏋️ Training neural network...")
epochs = 150
batch_size = 32

# Create data loaders
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

best_val_loss = float('inf')
patience_counter = 0

for epoch in range(epochs):
    # Training phase
    model.train()
    train_loss = 0.0
    
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            val_loss += loss.item()
    
    train_loss /= len(train_loader)
    val_loss /= len(test_loader)
    
    scheduler.step(val_loss)
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
    else:
        patience_counter += 1
    
    if (epoch + 1) % 30 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    if patience_counter >= 20:
        print(f"Early stopping at epoch {epoch+1}")
        break

# Final evaluation
print("\n📈 Evaluating final model...")
model.eval()
with torch.no_grad():
    y_pred_tensor = model(X_test_tensor)
    y_pred = y_pred_tensor.cpu().numpy().flatten()

y_test_np = y_test.values

# Calculate metrics
mse = mean_squared_error(y_test_np, y_pred)
mae = mean_absolute_error(y_test_np, y_pred)
r2 = r2_score(y_test_np, y_pred)
rmse = np.sqrt(mse)

print(f"\n🎯 Final Performance Metrics:")
print(f"   📊 R² Score: {r2:.4f}")
print(f"   📊 Mean Squared Error: ${mse:.2f}")
print(f"   📊 Mean Absolute Error: ${mae:.2f}")
print(f"   📊 Root Mean Squared Error: ${rmse:.2f}")

# Determine model quality
if r2 > 0.8:
    print("🎉 Excellent model performance!")
elif r2 > 0.6:
    print("✅ Good model performance!")
elif r2 > 0.4:
    print("⚠️ Moderate model performance")
else:
    print("❌ Poor model performance - consider feature engineering")

# Save trained model
print("\n💾 Saving trained model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'input_size': input_size,
    'hidden_sizes': [128, 64, 32],
    'dropout_rate': 0.3,
    'features': feature_columns,
    'performance': {
        'r2_score': r2,
        'mse': mse,
        'mae': mae,
        'rmse': rmse
    }
}, 'clv_trained_model.pth')

with open('clv_trained_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('clv_trained_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

with open('clv_trained_features.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)

print("✅ Model saved as: clv_trained_model.pth")
print("✅ Scaler saved as: clv_trained_scaler.pkl")
print("✅ Encoders saved as: clv_trained_encoders.pkl")
print("✅ Features saved as: clv_trained_features.pkl")

print(f"\n🎉 Deep Learning CLV Training Complete!")
print(f"📁 Model ready for Streamlit deployment")
print("=" * 50)
