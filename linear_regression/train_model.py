import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import pickle

print("Starting CLV Deep Learning Training")

# Load data
df = pd.read_csv('../aggregation/customer_aggregated.csv')
print(f"Data loaded: {len(df)} rows")

# Create CLV target
if 'customer_lifetime_value' not in df.columns:
    df['customer_lifetime_value'] = (df['total_revenue'] / df['total_orders']) * df['total_orders']

# Select features
features = ['age', 'annual_income', 'total_children', 'total_orders', 'total_quantity', 'total_revenue']
features = [f for f in features if f in df.columns]

X = df[features].fillna(0)
y = df['customer_lifetime_value'].fillna(0)

print(f"Features: {features}")
print(f"Data shape: {X.shape}")

# Neural Network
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

# Prepare data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert to tensors
X_train_tensor = torch.FloatTensor(X_train_scaled)
y_train_tensor = torch.FloatTensor(y_train.values.reshape(-1, 1))
X_test_tensor = torch.FloatTensor(X_test_scaled)

# Initialize model
model = CLVNet(len(features))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Training model...")

# Train
for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# Evaluate
model.eval()
with torch.no_grad():
    y_pred = model(X_test_tensor).numpy().flatten()

r2 = r2_score(y_test, y_pred)
print(f"R2 Score: {r2:.4f}")

# Save model
torch.save({
    'model_state_dict': model.state_dict(),
    'input_size': len(features),
    'features': features
}, 'clv_model.pth')

with open('clv_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('clv_features.pkl', 'wb') as f:
    pickle.dump(features, f)

print("Model saved successfully!")
print("Files: clv_model.pth, clv_scaler.pkl, clv_features.pkl")
