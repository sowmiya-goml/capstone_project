import torch
import pandas as pd
import numpy as np

print("🚀 Testing Deep Learning Environment")
print("=" * 40)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

# Test basic tensor operations
x = torch.randn(3, 3)
print(f"Test tensor:\n{x}")

# Test data loading
try:
    df = pd.read_csv('../aggregation/customer_aggregated.csv')
    print(f"✅ Data loaded successfully: {len(df)} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
except Exception as e:
    print(f"❌ Error loading data: {e}")

print("✅ Environment test complete!")
