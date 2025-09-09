"""
Deep Learning Customer Lifetime Value Predictor using PyTorch
This script trains a neural network to predict CLV and saves the model
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class CLVDataset(Dataset):
    """Custom Dataset for CLV data"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y.reshape(-1, 1))
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class CLVNeuralNetwork(nn.Module):
    """Deep Neural Network for CLV Prediction"""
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

class CLVDeepLearningPredictor:
    """Complete CLV Deep Learning System"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_columns = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
    
    def load_and_preprocess_data(self, data_path):
        """Load and preprocess the customer data"""
        print("Loading and preprocessing data...")
        
        # Load the aggregated customer data
        df = pd.read_csv(data_path)
        print(f"Loaded {len(df)} records")
        print(f"Columns: {list(df.columns)}")
        
        # Create target variable (CLV) if not exists
        if 'customer_lifetime_value' not in df.columns:
            # Calculate CLV as: (Average Order Value * Purchase Frequency * Customer Lifetime)
            df['avg_order_value'] = df['total_revenue'] / df['total_orders']
            df['purchase_frequency'] = df['total_orders'] / df['customer_lifetime_days'] * 365
            df['customer_lifetime_value'] = (
                df['avg_order_value'] * 
                df['purchase_frequency'] * 
                (df['customer_lifetime_days'] / 365)
            )
        
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        # Select features for training
        feature_columns = [
            'age', 'annual_income', 'total_children', 'total_orders',
            'total_quantity', 'total_revenue', 'avg_product_price',
            'customer_lifetime_days'
        ]
        
        categorical_columns = ['marital_status', 'gender', 'homeowner', 'education']
        
        # Encode categorical variables
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                feature_columns.append(f'{col}_encoded')
        
        # Store feature columns
        self.feature_columns = [col for col in feature_columns if col in df.columns]
        
        # Prepare features and target
        X = df[self.feature_columns].copy()
        y = df['customer_lifetime_value'].copy()
        
        print(f"Feature columns: {self.feature_columns}")
        print(f"Target variable shape: {y.shape}")
        print(f"Feature matrix shape: {X.shape}")
        
        return X, y
    
    def train_model(self, X, y, test_size=0.2, epochs=100, batch_size=32, learning_rate=0.001):
        """Train the deep learning model"""
        print("Starting model training...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale the features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert to PyTorch tensors
        train_dataset = CLVDataset(X_train_scaled, y_train.values)
        test_dataset = CLVDataset(X_test_scaled, y_test.values)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Initialize model
        input_size = X_train_scaled.shape[1]
        self.model = CLVNeuralNetwork(input_size).to(self.device)
        
        # Loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # Training loop
        train_losses = []
        val_losses = []
        
        print(f"Training for {epochs} epochs...")
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(test_loader)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            scheduler.step(val_loss)
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Final evaluation
        self.model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test_scaled).to(self.device)
            y_pred = self.model(X_test_tensor).cpu().numpy().flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n🎯 Model Training Complete!")
        print(f"📊 Performance Metrics:")
        print(f"   - R² Score: {r2:.4f}")
        print(f"   - Mean Squared Error: {mse:.2f}")
        print(f"   - Mean Absolute Error: {mae:.2f}")
        print(f"   - Root Mean Squared Error: {np.sqrt(mse):.2f}")
        
        return {
            'r2_score': r2,
            'mse': mse,
            'mae': mae,
            'rmse': np.sqrt(mse)
        }
    
    def save_model(self, model_path='clv_deep_learning_model.pth', scaler_path='clv_scaler.pkl', 
                   encoders_path='clv_label_encoders.pkl', features_path='clv_features.pkl'):
        """Save the trained model and preprocessing objects"""
        print("Saving model and preprocessing objects...")
        
        # Save PyTorch model
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_size': len(self.feature_columns),
            'model_architecture': {
                'hidden_sizes': [128, 64, 32],
                'dropout_rate': 0.3
            }
        }, model_path)
        
        # Save scaler
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save label encoders
        with open(encoders_path, 'wb') as f:
            pickle.dump(self.label_encoders, f)
        
        # Save feature columns
        with open(features_path, 'wb') as f:
            pickle.dump(self.feature_columns, f)
        
        print(f"✅ Model saved to: {model_path}")
        print(f"✅ Scaler saved to: {scaler_path}")
        print(f"✅ Label encoders saved to: {encoders_path}")
        print(f"✅ Feature columns saved to: {features_path}")
    
    def predict(self, customer_data):
        """Make predictions for new customer data"""
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained or loaded!")
        
        # Ensure customer_data is a DataFrame
        if isinstance(customer_data, dict):
            customer_data = pd.DataFrame([customer_data])
        
        # Apply preprocessing
        X_scaled = self.scaler.transform(customer_data[self.feature_columns])
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            prediction = self.model(X_tensor).cpu().numpy().flatten()
        
        return prediction[0] if len(prediction) == 1 else prediction

def main():
    """Main training function"""
    print("🚀 Starting Deep Learning CLV Model Training")
    print("=" * 50)
    
    # Initialize predictor
    predictor = CLVDeepLearningPredictor()
    
    # Load data (try multiple possible paths)
    data_paths = [
        '../aggregation/customer_aggregated.csv',
        'd:/AdventureWorks/aggregation/customer_aggregated.csv',
        'customer_aggregated.csv'
    ]
    
    data_loaded = False
    for path in data_paths:
        if os.path.exists(path):
            try:
                X, y = predictor.load_and_preprocess_data(path)
                data_loaded = True
                print(f"✅ Data loaded from: {path}")
                break
            except Exception as e:
                print(f"❌ Failed to load from {path}: {e}")
                continue
    
    if not data_loaded:
        print("❌ Could not load data from any path!")
        return
    
    # Train the model
    metrics = predictor.train_model(X, y, epochs=150, batch_size=32, learning_rate=0.001)
    
    # Save the model
    predictor.save_model()
    
    print("\n🎉 Deep Learning CLV Model Training Complete!")
    print("📁 All model files saved and ready for Streamlit UI")

if __name__ == "__main__":
    main()
