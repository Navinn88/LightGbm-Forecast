# Demand Forecasting with LightGBM Multi-Model System

A comprehensive demand forecasting system using individual LightGBM models for each product, with recursive walk-forward testing that conforms to real-world forecasting constraints.

## Project Overview

This system trains separate LightGBM models for each product (SKU) to capture item-specific patterns and seasonality. Each model is trained on historical data and validated using a time-based split that prevents data leakage. The system includes an interactive Streamlit dashboard for visualization and analysis.

## Project Structure

### Core Training and Prediction Files

- **`train_multi_item_models.py`** - Main training script that creates individual LightGBM models for each product
- **`multi_model_predictor.py`** - Prediction engine that loads trained models and generates recursive forecasts
- **`multi_model_dashboard.py`** - Interactive Streamlit dashboard for visualizing forecasts and performance metrics

### Data Preparation and Processing

- **`prepare_top10_network_data.py`** - Script to load raw data, filter to top 10 items, aggregate network-wide, and create train/validation splits
- **`holidays_events.csv`** - Holiday calendar data used for feature engineering
- **`items.csv`** - Product catalog with item metadata
- **`stores.csv`** - Store information and clustering data
- **`oil.csv` - Oil price data for economic context
- **`transactions.csv`** - Historical transaction records

### Training Data

- **`top10_network_train.csv`** - Training dataset for the top 10 products
- **`top10_network_validation.csv`** - Validation dataset for model evaluation
- **`top10_network_full.csv`** - Complete dataset combining training and validation

### Model Files

- **`models/`** - Directory containing individual trained LightGBM models (one per product)
- **`lightgbm_top10_model.pkl`** - Legacy single model file (not used in current system)

### Configuration

- **`requirements.txt`** - Python dependencies including LightGBM, Streamlit, and data processing libraries

## Model Architecture

### LightGBM Configuration

Each product model uses the following LightGBM parameters:
- **Objective**: `regression_l1` (Mean Absolute Error optimization)
- **Metric**: `l1` (MAE for evaluation)
- **Learning Rate**: 0.1
- **Number of Estimators**: 100
- **Max Depth**: 6
- **Min Child Samples**: 20
- **Subsample**: 0.8
- **Regularization**: Alpha (L1) = 0.1, Lambda (L2) = 0.1

### Feature Engineering

The system creates comprehensive features for each product:

#### Calendar Features
- `year`, `month`, `day`, `day_of_week`, `day_of_year`
- `is_weekend` (boolean flag)
- `time_idx` (sequential time index)
- `is_holiday` (holiday indicator from holidays_events.csv)

#### Lag Features
- `sales_lag_7`, `sales_lag_14`, `sales_lag_30` (previous day sales)

#### Rolling Statistics
- `sales_rolling_mean_[7,14,30,60,90]` (rolling averages over different windows)
- `sales_rolling_std_[7,28]` (rolling standard deviations)
- `sales_rolling_median_7` (rolling median)

#### Exponential Moving Averages
- `sales_ema_[7,28]` (exponential moving averages)

#### Promotional Features
- `total_stores_on_promo` (number of stores with promotions)
- `has_promo` (boolean promotion indicator)

#### Network Features
- `num_stores_selling` (number of stores selling the item)
- `item_encoded` (item identifier encoding)

### Training Process

1. **Data Split**: Time-based split ensuring no future data leakage
2. **Feature Creation**: Features generated on combined timeline, then split by date boundary
3. **Model Training**: Individual LightGBM model trained for each product
4. **Validation**: Performance evaluated on held-out validation set
5. **Model Persistence**: Trained models saved to `models/` directory

### Prediction Process

1. **Model Loading**: Individual models loaded based on product selection
2. **Feature Generation**: Features created using only historical data available at forecast time
3. **Recursive Forecasting**: Multi-step predictions using previous predictions as features
4. **Forecast Bounds**: Predictions constrained to non-negative values with historical bounds

## Data Integrity and Leakage Prevention

### Critical Anti-Leakage Measures

- **Feature Timeline**: Features created on combined train/validation data, then split by date boundary
- **Rolling Windows**: All rolling statistics use only historical data available at each timestamp
- **Validation Features**: No future information used to create validation features
- **Real-world Simulation**: Prediction pipeline mirrors actual forecasting constraints

### Data Flow

```
Raw Data → prepare_top10_network_data.py → Train/Val Split
    ↓
Feature Engineering (combined timeline) → Date-based Split
    ↓
Model Training (train features only) → Model Persistence
    ↓
Prediction (historical features only) → Forecast Generation
```

## Performance Metrics

The system tracks comprehensive performance indicators:

- **Forecast Accuracy**: Overall prediction accuracy
- **Daily MAPE Average**: Mean Absolute Percentage Error averaged across forecast horizon
- **Bias**: Average difference between predicted and actual values
- **Bias %**: Bias as percentage of actual values
- **Forecast MAE**: Mean Absolute Error of predictions
- **Volume Accuracy**: Ratio of total predicted vs actual volume

## Quick Start

### Prerequisites
- Python 3.8+
- Required packages: `pip install -r requirements.txt`

### Training Models
```bash
python train_multi_item_models.py
```

### Launching Dashboard
```bash
python -m streamlit run multi_model_dashboard.py
```

### Making Predictions
```python
from multi_model_predictor import MultiModelPredictor

predictor = MultiModelPredictor()
forecast = predictor.predict(item_id=1473474, horizon_days=30)
```

## Dashboard Features

The Streamlit dashboard provides:
- **Item Selection**: Choose from available products
- **Forecast Configuration**: Set prediction horizon (7-30 days)
- **Performance Visualization**: Interactive charts showing actual vs predicted values
- **Metrics Display**: Comprehensive performance indicators
- **Model Information**: Details about the LightGBM architecture and training approach

## System Requirements

- **Memory**: Minimum 4GB RAM (8GB recommended for large datasets)
- **Storage**: 500MB for models and data
- **Processing**: Multi-core CPU recommended for training

## Troubleshooting

### Common Issues
- **Port Conflicts**: Use `--server.port` flag for Streamlit
- **Memory Errors**: Reduce batch size or use smaller datasets
- **Feature Mismatch**: Ensure consistent feature engineering between training and prediction

### Performance Optimization
- **Model Tuning**: Adjust LightGBM hyperparameters in `train_multi_item_models.py`
- **Feature Selection**: Modify feature engineering in the training script
- **Data Quality**: Ensure clean, consistent data format

## Future Enhancements

- **Ensemble Methods**: Combine multiple model types
- **Advanced Features**: Additional external factors (weather, events)
- **Automated Tuning**: Hyperparameter optimization
- **Real-time Updates**: Incremental model retraining
- **API Integration**: RESTful prediction endpoints

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.
