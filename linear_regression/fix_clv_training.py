import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle

print("Starting Real CLV Model Training with Actual Data")
print("=" * 55)

# Load real customer data
try:
    df = pd.read_csv('../aggregation/customer_aggregated.csv')
    print(f"✅ Data loaded: {len(df)} customers")
    print(f"Columns available: {list(df.columns)}")
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit()

# Check and create CLV target
if 'customer_lifetime_value' not in df.columns:
    # Calculate realistic CLV: Average Order Value * Purchase Frequency * Customer Lifespan
    df['avg_order_value'] = df['total_revenue'] / df['total_orders']
    df['annual_orders'] = df['total_orders'] / (df['customer_lifetime_days'] / 365)
    df['customer_lifetime_value'] = (
        df['avg_order_value'] * 
        df['annual_orders'] * 
        (df['customer_lifetime_days'] / 365)
    )
    print("✅ CLV calculated from purchase behavior")

# Handle missing values
df = df.fillna(df.median(numeric_only=True))

# Select the exact features we want to use
available_features = [
    'age', 'annual_income', 'total_children', 'total_orders',
    'total_quantity', 'total_revenue'
]

# Check which features actually exist
final_features = []
for feature in available_features:
    if feature in df.columns:
        final_features.append(feature)
        print(f"✅ Feature available: {feature}")
    else:
        print(f"❌ Feature missing: {feature}")

# Prepare training data
X = df[final_features].copy()
y = df['customer_lifetime_value'].copy()

print(f"\n📊 Training data prepared:")
print(f"   - Features: {final_features}")
print(f"   - Data shape: {X.shape}")
print(f"   - CLV range: ${y.min():.2f} - ${y.max():.2f}")
print(f"   - CLV mean: ${y.mean():.2f}")

# Simple but effective neural network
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

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n🔧 Data preprocessing complete:")
print(f"   - Training samples: {X_train_scaled.shape[0]}")
print(f"   - Test samples: {X_test_scaled.shape[0]}")
print(f"   - Features scaled with StandardScaler")

# Convert to tensors
X_train_tensor = torch.FloatTensor(X_train_scaled)
y_train_tensor = torch.FloatTensor(y_train.values.reshape(-1, 1))
X_test_tensor = torch.FloatTensor(X_test_scaled)

# Initialize model
model = CLVNet(len(final_features))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print(f"\n🧠 Neural network initialized:")
print(f"   - Input features: {len(final_features)}")
print(f"   - Architecture: {len(final_features)} → 64 → 32 → 1")
print(f"   - Parameters: {sum(p.numel() for p in model.parameters())}")

# Train model
print(f"\n🏋️ Training neural network...")
epochs = 200
best_loss = float('inf')

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    
    if epoch % 40 == 0:
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_tensor)
            test_loss = criterion(test_outputs, torch.FloatTensor(y_test.values.reshape(-1, 1)))
            print(f"   Epoch {epoch:3d}: Train Loss = {loss.item():.4f}, Test Loss = {test_loss.item():.4f}")
        
        if test_loss.item() < best_loss:
            best_loss = test_loss.item()

# Final evaluation
model.eval()
with torch.no_grad():
    y_pred = model(X_test_tensor).numpy().flatten()

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"\n🎯 Final Model Performance:")
print(f"   📊 R² Score: {r2:.4f}")
print(f"   📊 MSE: {mse:.2f}")
print(f"   📊 MAE: {mae:.2f}")
print(f"   📊 RMSE: {np.sqrt(mse):.2f}")

if r2 > 0.7:
    print("   ✅ Excellent model performance!")
elif r2 > 0.5:
    print("   ✅ Good model performance!")
else:
    print("   ⚠️ Model needs improvement")

# Save the properly trained model
torch.save({
    'model_state_dict': model.state_dict(),
    'input_size': len(final_features),
    'features': final_features,
    'performance': {
        'r2_score': r2,
        'mse': mse,
        'mae': mae
    }
}, 'clv_model.pth')

with open('clv_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('clv_features.pkl', 'wb') as f:
    pickle.dump(final_features, f)

print(f"\n💾 Model saved successfully:")
print(f"   - Model: clv_model.pth")
print(f"   - Scaler: clv_scaler.pkl")
print(f"   - Features: clv_features.pkl")

# Test prediction with sample data
print(f"\n🔮 Testing prediction with sample customer:")
sample_customer = {
    'age': 35,
    'annual_income': 60000,
    'total_children': 2,
    'total_orders': 8,
    'total_quantity': 25,
    'total_revenue': 2000
}

# Prepare sample input
sample_input = []
for feature in final_features:
    if feature in sample_customer:
        sample_input.append(sample_customer[feature])
    else:
        sample_input.append(0)

sample_scaled = scaler.transform([sample_input])
with torch.no_grad():
    sample_pred = model(torch.FloatTensor(sample_scaled)).item()

print(f"   Sample Input: {sample_customer}")
print(f"   Predicted CLV: ${sample_pred:.2f}")

print(f"\n🎉 Training Complete! Model ready for Streamlit app.")
print("=" * 55)
