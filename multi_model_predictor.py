#!/usr/bin/env python3
"""
Multi-Model Prediction Service
Handles loading and prediction with multiple item-specific models
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MultiModelPredictor:
    def __init__(self, model_dir="models"):
        """Initialize the multi-model predictor"""
        self.model_dir = model_dir
        self.models = {}
        self.metadata = {}
        self.feature_cols = []
        self.loaded = False
    
    def load_models(self):
        """Load all trained models"""
        print("📦 Loading trained models...")
        
        # Load metadata
        metadata_path = os.path.join(self.model_dir, "model_metadata.pkl")
        if os.path.exists(metadata_path):
            self.metadata = joblib.load(metadata_path)
            print(f"   ✅ Loaded metadata for {len(self.metadata)} items")
        else:
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load feature columns
        feature_path = os.path.join(self.model_dir, "feature_columns.pkl")
        if os.path.exists(feature_path):
            self.feature_cols = joblib.load(feature_path)
            print(f"   ✅ Loaded {len(self.feature_cols)} feature columns")
        else:
            raise FileNotFoundError(f"Feature columns file not found: {feature_path}")
        
        # Load individual models
        for item_id in self.metadata.keys():
            model_path = os.path.join(self.model_dir, f"lightgbm_item_{item_id}.pkl")
            if os.path.exists(model_path):
                self.models[item_id] = joblib.load(model_path)
                print(f"   ✅ Loaded model for item {item_id}")
            else:
                print(f"   ⚠️  Model file not found for item {item_id}: {model_path}")
        
        self.loaded = True
        print(f"🎯 Successfully loaded {len(self.models)} models")
    
    def create_features_for_prediction(self, historical_data, forecast_date, item_id):
        """Create features for a single prediction"""
        # Sort historical data
        hist_data = historical_data.sort_values('date')
        
        # Load holidays data for holiday flag
        try:
            if not hasattr(self, '_holiday_dates'):
                holidays = pd.read_csv('holidays_events.csv', parse_dates=['date'])
                self._holiday_dates = set(holidays['date'].dt.date)
            
            is_holiday = 1 if forecast_date.date() in self._holiday_dates else 0
        except FileNotFoundError:
            is_holiday = 0
        
        # Calendar features for forecast date
        features = {
            'year': forecast_date.year,
            'month': forecast_date.month,
            'day': forecast_date.day,
            'day_of_week': forecast_date.weekday(),
            'is_weekend': 1 if forecast_date.weekday() >= 5 else 0,
            'day_of_year': forecast_date.timetuple().tm_yday,
            'time_idx': (forecast_date - hist_data['date'].min()).days,
            'item_encoded': 0,
            'is_holiday': is_holiday
        }
        
        # Standard lag features (revert to original)
        for lag in [7, 14, 30]:
            lag_date = forecast_date - pd.Timedelta(days=lag)
            lag_row = hist_data[hist_data['date'] == lag_date]
            
            if len(lag_row) > 0:
                features[f'sales_lag_{lag}'] = lag_row['target'].iloc[0]
            else:
                features[f'sales_lag_{lag}'] = 0
        
        # Rolling features
        for window in [7, 14, 30, 60, 90]:
            window_start = forecast_date - pd.Timedelta(days=window)
            window_data = hist_data[
                (hist_data['date'] >= window_start) & 
                (hist_data['date'] < forecast_date)
            ]
            
            if len(window_data) >= min(7, window):
                features[f'sales_rolling_mean_{window}'] = window_data['target'].mean()
            else:
                features[f'sales_rolling_mean_{window}'] = 0
        
        # Rolling standard deviation features
        for window in [7, 28]:
            window_start = forecast_date - pd.Timedelta(days=window)
            window_data = hist_data[
                (hist_data['date'] >= window_start) & 
                (hist_data['date'] < forecast_date)
            ]
            
            if len(window_data) >= min(7, window):
                features[f'sales_rolling_std_{window}'] = window_data['target'].std()
            else:
                features[f'sales_rolling_std_{window}'] = 0
        
        # Rolling median feature
        window_start = forecast_date - pd.Timedelta(days=7)
        window_data = hist_data[
            (hist_data['date'] >= window_start) & 
            (hist_data['date'] < forecast_date)
        ]
        
        if len(window_data) >= 7:
            features['sales_rolling_median_7'] = window_data['target'].median()
        else:
            features['sales_rolling_median_7'] = 0
        
        # Exponential Moving Average features
        for window in [7, 28]:
            # For EMA, we need to calculate it properly from historical data
            ema_data = hist_data[hist_data['date'] < forecast_date].tail(window * 2)  # Get more data for EMA calculation
            if len(ema_data) >= window:
                ema_value = ema_data['target'].ewm(span=window, adjust=False).mean().iloc[-1]
                features[f'sales_ema_{window}'] = ema_value
            else:
                features[f'sales_ema_{window}'] = 0
        
        return features
    
    def predict_item_recursive(self, item_id, historical_data, forecast_days=30):
        """Make recursive predictions for a single item"""
        if not self.loaded:
            self.load_models()
        
        if item_id not in self.models:
            raise ValueError(f"Model not found for item {item_id}")
        
        model = self.models[item_id]
        
        # Prepare historical data
        hist_data = historical_data.copy()
        if 'target' not in hist_data.columns:
            hist_data['target'] = hist_data['unit_sales']
        
        # Get forecast start date
        last_date = hist_data['date'].max()
        forecast_start = last_date + pd.Timedelta(days=1)
        
        results = []
        
        # Make recursive predictions
        for day in range(forecast_days):
            forecast_date = forecast_start + pd.Timedelta(days=day)
            
            # Create features
            features = self.create_features_for_prediction(hist_data, forecast_date, item_id)
            
            # Convert to DataFrame
            feature_df = pd.DataFrame([features])
            
            # Ensure all required features are present
            for col in self.feature_cols:
                if col not in feature_df.columns:
                    feature_df[col] = 0
            
            # Make prediction using the expected feature columns
            X_pred = feature_df[self.feature_cols].fillna(0)
            prediction = model.predict(X_pred)[0]
            
            # Apply bounds
            prediction = max(0, prediction)
            
            # Apply reasonable upper bound based on historical data
            if len(hist_data) > 0:
                item_avg = hist_data['target'].mean()
                max_reasonable = max(item_avg * 10, 1000)
                prediction = min(prediction, max_reasonable)
            
            # Store result
            results.append({
                'date': forecast_date,
                'item_nbr': item_id,
                'predicted': prediction,
                'day': day + 1
            })
            
            # Update historical data with prediction for next iteration
            new_row = pd.DataFrame({
                'date': [forecast_date],
                'item_nbr': [item_id],
                'target': [prediction]
            })
            hist_data = pd.concat([hist_data, new_row], ignore_index=True)
        
        return pd.DataFrame(results)
    
    def predict_all_items(self, forecast_days=30):
        """Make predictions for all available items"""
        if not self.loaded:
            self.load_models()
        
        # Load historical data
        train_data = pd.read_csv('top10_network_train.csv', parse_dates=['date'])
        
        all_predictions = []
        
        for item_id in self.models.keys():
            print(f"🔮 Predicting for item {item_id}...")
            
            # Get historical data for this item
            item_history = train_data[train_data['item_nbr'] == item_id].copy()
            
            # Make predictions
            predictions = self.predict_item_recursive(item_id, item_history, forecast_days)
            all_predictions.append(predictions)
        
        # Combine all predictions
        combined_predictions = pd.concat(all_predictions, ignore_index=True)
        
        print(f"✅ Generated {len(combined_predictions)} total predictions")
        return combined_predictions
    
    def get_model_info(self):
        """Get information about loaded models"""
        if not self.loaded:
            self.load_models()
        
        info = []
        for item_id, metadata in self.metadata.items():
            info.append({
                'item_id': item_id,
                'mape': metadata.get('val_mape', 'N/A'),
                'mae': metadata.get('val_mae', 'N/A'),
                'train_samples': metadata.get('train_samples', 'N/A'),
                'trained_date': metadata.get('trained_date', 'N/A')
            })
        
        return pd.DataFrame(info)
    
    def predict_single_item_dashboard(self, item_id, forecast_days=30):
        """Predict for dashboard use - returns formatted data"""
        if not self.loaded:
            self.load_models()
        
        # Load historical data
        train_data = pd.read_csv('top10_network_train.csv', parse_dates=['date'])
        item_history = train_data[train_data['item_nbr'] == item_id].copy()
        
        # Make predictions
        predictions = self.predict_item_recursive(item_id, item_history, forecast_days)
        
        # Format for dashboard
        predictions['type'] = 'Forecast'
        predictions['unit_sales'] = predictions['predicted']
        
        return predictions[['date', 'item_nbr', 'unit_sales', 'type']]

def main():
    """Test the prediction service"""
    predictor = MultiModelPredictor()
    
    # Test loading
    predictor.load_models()
    
    # Show model info
    info = predictor.get_model_info()
    print("\n📊 MODEL INFORMATION:")
    print(info.to_string(index=False))
    
    # Test prediction for one item
    if len(predictor.models) > 0:
        test_item = list(predictor.models.keys())[0]
        print(f"\n🔮 Testing prediction for item {test_item}...")
        
        predictions = predictor.predict_single_item_dashboard(test_item, forecast_days=7)
        print(predictions.head())

if __name__ == "__main__":
    main()
