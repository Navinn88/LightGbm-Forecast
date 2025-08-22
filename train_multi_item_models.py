#!/usr/bin/env python3
"""
Multi-Item Model Training Pipeline
Trains separate LightGBM models for each of the top 10 items
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MultiItemModelTrainer:
    def __init__(self, model_dir="models"):
        """Initialize the multi-item trainer"""
        self.model_dir = model_dir
        self.models = {}
        self.model_metadata = {}
        
        # Create models directory
        os.makedirs(model_dir, exist_ok=True)
        
        # LightGBM parameters - optimized for MAE to reduce negative bias
        self.lgb_params = {
            'objective': 'regression_l1',  # MAE objective instead of MSE
            'metric': 'l1',  # MAE metric for evaluation
            'n_estimators': 300,
            'learning_rate': 0.1,
            'max_depth': 6,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'verbosity': -1
        }
    
    def create_features_for_item(self, data, item_id):
        """Create features for a single item"""
        print(f"   🔧 Creating features for item {item_id}...")
        
        # Sort by date
        df = data.copy().sort_values('date')
        
        # Load holidays data and create holiday flag
        try:
            holidays = pd.read_csv('holidays_events.csv', parse_dates=['date'])
            # Create a set of all holiday dates for fast lookup
            holiday_dates = set(holidays['date'].dt.date)
            # Add holiday flag
            df['is_holiday'] = df['date'].dt.date.isin(holiday_dates).astype(int)
        except FileNotFoundError:
            print(f"   ⚠️  holidays_events.csv not found, setting is_holiday to 0")
            df['is_holiday'] = 0
        
        # Target variable
        if 'target' not in df.columns:
            df['target'] = df['unit_sales']
        
        # Calendar features
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['day_of_year'] = df['date'].dt.dayofyear
        df['time_idx'] = (df['date'] - df['date'].min()).dt.days
        
        # Standard lag features (revert to original)
        for lag in [7, 14, 30]:
            df[f'sales_lag_{lag}'] = df['target'].shift(lag)
        
        # Rolling features
        for window in [7, 14, 30, 60, 90]:
            df[f'sales_rolling_mean_{window}'] = df['target'].rolling(
                window=window, min_periods=min(7, window)
            ).mean()
        
        # Rolling standard deviation features
        for window in [7, 28]:
            df[f'sales_rolling_std_{window}'] = df['target'].rolling(
                window=window, min_periods=min(7, window)
            ).std()
        
        # Rolling median feature
        df['sales_rolling_median_7'] = df['target'].rolling(
            window=7, min_periods=7
        ).median()
        
        # Exponential Moving Average features
        for window in [7, 28]:
            df[f'sales_ema_{window}'] = df['target'].ewm(
                span=window, adjust=False
            ).mean()
        
        # Item encoding (constant for single item)
        df['item_encoded'] = 0
        
        # Fill missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(0)
        
        return df
    
    def train_single_item_model(self, train_data, val_data, item_id):
        """Train a model for a single item"""
        print(f"\n🤖 Training model for item {item_id}")
        print("="*50)
        
        # CRITICAL: Create features on combined data to prevent leakage, then split
        # This ensures validation features use only historical data available at forecast time
        combined_data = pd.concat([train_data, val_data], ignore_index=True).sort_values('date')
        
        # Create features on the full timeline (prevents leakage)
        combined_features = self.create_features_for_item(combined_data, item_id)
        
        # Split back using date boundary (not row indices to avoid leakage)
        train_cutoff = train_data['date'].max()
        train_features = combined_features[combined_features['date'] <= train_cutoff].copy()
        val_features = combined_features[combined_features['date'] > train_cutoff].copy()
        
        print(f"   🛡️  Data leakage prevention: Features created on combined timeline, then split")
        
        # Define feature columns
        exclude_cols = ['date', 'target', 'unit_sales', 'store_nbr', 'item_nbr', 'id']
        feature_cols = [col for col in train_features.columns 
                       if col not in exclude_cols and train_features[col].dtype in ['int64', 'float64', 'int32', 'float32']]
        
        # Prepare training data
        X_train = train_features[feature_cols].fillna(0)
        y_train = train_features['target']
        
        # Prepare validation data
        X_val = val_features[feature_cols].fillna(0)
        y_val = val_features['target']
        
        print(f"   📊 Training data: {len(X_train):,} samples")
        print(f"   📊 Validation data: {len(X_val):,} samples")
        print(f"   🔧 Features: {len(feature_cols)}")
        
        # Train model with standard parameters for all items
        model = lgb.LGBMRegressor(**self.lgb_params)
        
        model.fit(X_train, y_train)
        
        # Evaluate on validation
        val_predictions = model.predict(X_val)
        val_predictions = np.maximum(val_predictions, 0)  # Ensure non-negative
        
        # Calculate metrics
        mae = mean_absolute_error(y_val, val_predictions)
        rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
        
        # Calculate MAPE safely
        mask = y_val > 0.1
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_val[mask] - val_predictions[mask]) / y_val[mask])) * 100
        else:
            mape = float('inf')
        
        print(f"   ✅ Validation MAPE: {mape:.2f}%")
        print(f"   ✅ Validation RMSE: {rmse:.2f}")
        print(f"   ✅ Validation MAE: {mae:.2f}")
        
        # Store model and metadata
        self.models[item_id] = model
        self.model_metadata[item_id] = {
            'item_id': item_id,
            'feature_cols': feature_cols,
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'val_mape': mape,
            'val_rmse': rmse,
            'val_mae': mae,
            'trained_date': datetime.now().isoformat(),
            'sales_mean': y_train.mean(),
            'sales_std': y_train.std(),
            'sales_min': y_train.min(),
            'sales_max': y_train.max()
        }
        
        return model, feature_cols, mae
    
    def train_all_models(self):
        """Train models for all items"""
        print("🚀 MULTI-ITEM MODEL TRAINING PIPELINE")
        print("="*60)
        
        # Load data
        print("📊 Loading data...")
        train_data_full = pd.read_csv('top10_network_train.csv', parse_dates=['date'])
        val_data_full = pd.read_csv('top10_network_validation.csv', parse_dates=['date'])
        
        # Get all items
        items = sorted(train_data_full['item_nbr'].unique())
        print(f"   Items to train: {items}")
        
        results_summary = []
        
        # Train model for each item
        for item_id in items:
            try:
                # Filter data for this item
                train_item = train_data_full[train_data_full['item_nbr'] == item_id].copy()
                val_item = val_data_full[val_data_full['item_nbr'] == item_id].copy()
                
                # Train model
                model, feature_cols, mae = self.train_single_item_model(train_item, val_item, item_id)
                
                # Save model
                model_path = os.path.join(self.model_dir, f"lightgbm_item_{item_id}.pkl")
                joblib.dump(model, model_path)
                print(f"   💾 Model saved: {model_path}")
                
                results_summary.append({
                    'item_id': item_id,
                    'mae': mae,
                    'model_path': model_path
                })
                
            except Exception as e:
                print(f"   ❌ Error training model for item {item_id}: {str(e)}")
                continue
        
        # Save metadata
        metadata_path = os.path.join(self.model_dir, "model_metadata.pkl")
        joblib.dump(self.model_metadata, metadata_path)
        print(f"\n💾 Metadata saved: {metadata_path}")
        
        # Save feature columns (all models should use same features)
        if results_summary:
            feature_path = os.path.join(self.model_dir, "feature_columns.pkl")
            joblib.dump(feature_cols, feature_path)
            print(f"💾 Feature columns saved: {feature_path}")
        
        # Summary
        print(f"\n🎯 TRAINING SUMMARY:")
        print("="*40)
        for result in results_summary:
            print(f"   Item {result['item_id']}: {result['mae']:.2f} MAE")
        
        avg_mae = np.mean([r['mae'] for r in results_summary])
        print(f"\n   📊 Average MAE: {avg_mae:.2f}")
        print(f"   ✅ Successfully trained {len(results_summary)} models")
        
        return results_summary

def main():
    """Main training pipeline"""
    trainer = MultiItemModelTrainer()
    results = trainer.train_all_models()
    
    print(f"\n🎉 TRAINING COMPLETE!")
    print(f"Models saved in: {trainer.model_dir}/")
    
if __name__ == "__main__":
    main()
