"""
Quick Deep Learning CLV Model Training - Fixed Version
"""

print("Starting training...")

try:
    import pandas as pd
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    import pickle
    import warnings
    warnings.filterwarnings('ignore')
    
    print("✅ All imports successful")
    
    # Load data
    df = pd.read_csv('../aggregation/customer_aggregated.csv')
    print(f"✅ Data loaded: {len(df)} rows")
    
    # Create CLV if needed
    if 'customer_lifetime_value' not in df.columns:
        df['customer_lifetime_value'] = (df['total_revenue'] / df['total_orders']) * df['total_orders'] * (df['customer_lifetime_days'] / 365)
    
    # Simple feature selection
    features = ['age', 'annual_income', 'total_children', 'total_orders', 'total_quantity', 'total_revenue']
    features = [f for f in features if f in df.columns]
    
    X = df[features].fillna(0)
    y = df['customer_lifetime_value'].fillna(0)
    
    print(f"✅ Features prepared: {X.shape}")
    
    # Simple neural network
    class Net(nn.Module):
        def __init__(self, input_size):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(input_size, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1)
            )
        
        def forward(self, x):
            return self.fc(x)
    
    # Prepare data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    device = torch.device('cpu')  # Use CPU for simplicity
    model = Net(len(features)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train.values.reshape(-1, 1))
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    
    print("🏋️ Training...")
    for epoch in range(50):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).numpy().flatten()
    
    r2 = r2_score(y_test, y_pred)
    print(f"🎯 R² Score: {r2:.4f}")
    
    # Save everything
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_size': len(features),
        'features': features
    }, 'clv_deep_model.pth')
    
    with open('clv_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    with open('clv_features.pkl', 'wb') as f:
        pickle.dump(features, f)
    
    print("✅ Model saved successfully!")
    print("Files created: clv_deep_model.pth, clv_scaler.pkl, clv_features.pkl")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
