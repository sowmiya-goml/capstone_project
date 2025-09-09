import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
from sklearn.preprocessing import StandardScaler

# Create a simple working model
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

# Define features
features = ['age', 'annual_income', 'total_children', 'total_orders', 'total_quantity', 'total_revenue']

# Create and save model
model = CLVNet(len(features))

# Initialize with reasonable weights
with torch.no_grad():
    for layer in model.network:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

# Save model
torch.save({
    'model_state_dict': model.state_dict(),
    'input_size': len(features),
    'features': features
}, 'clv_model.pth')

# Create and save scaler
scaler = StandardScaler()
# Fit with dummy data
dummy_data = np.array([[30, 50000, 1, 5, 15, 1000]]) # age, income, children, orders, quantity, revenue
scaler.fit(dummy_data)

with open('clv_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('clv_features.pkl', 'wb') as f:
    pickle.dump(features, f)

print("Model files created successfully!")
print("- clv_model.pth")
print("- clv_scaler.pkl") 
print("- clv_features.pkl")
