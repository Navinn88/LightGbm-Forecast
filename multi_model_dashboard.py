#!/usr/bin/env python3
"""
Multi-Model Demand Forecasting Dashboard
Interactive dashboard for individual item-specific models
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
from multi_model_predictor import MultiModelPredictor
import os
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Multi-Model Demand Forecast Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply dark theme styling
st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: white;
    }
    .stSidebar {
        background-color: #262730;
    }
    .stMetric {
        background-color: transparent;
        border: none;
        padding: 0px;
    }
    .stDataFrame {
        background-color: #262730;
    }
    .stMarkdown {
        color: white;
    }
    .stSubheader {
        color: white;
    }
    .stHeader {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_multi_model_predictor():
    """Load the multi-model predictor"""
    try:
        predictor = MultiModelPredictor()
        predictor.load_models()
        return predictor
    except Exception as e:
        st.error(f"Failed to load models: {str(e)}")
        st.error("Please run 'python train_multi_item_models.py' first to train the models")
        return None

@st.cache_data
def load_training_data():
    """Load training data for visualization"""
    try:
        return pd.read_csv('top10_network_train.csv', parse_dates=['date'])
    except FileNotFoundError:
        st.error("Training data file 'top10_network_train.csv' not found!")
        return pd.DataFrame()

@st.cache_data
def load_validation_data():
    """Load validation data for comparison"""
    try:
        return pd.read_csv('top10_network_validation.csv', parse_dates=['date'])
    except FileNotFoundError:
        st.error("Validation data file 'top10_network_validation.csv' not found!")
        return pd.DataFrame()

def create_forecast_chart(train_data, val_data, predictions, item_id):
    """Create an interactive forecast chart"""
    fig = go.Figure()
    
    # Historical training data (blue)
    if not train_data.empty:
        item_train = train_data[train_data['item_nbr'] == item_id]
        fig.add_trace(go.Scatter(
            x=item_train['date'],
            y=item_train['unit_sales'],
            mode='lines',
            name='Historical Training Data',
            line=dict(color='blue', width=2),
            hovertemplate='<b>Training</b><br>Date: %{x}<br>Sales: %{y}<extra></extra>'
        ))
    
    # Validation data (green) - actual future values
    if not val_data.empty:
        item_val = val_data[val_data['item_nbr'] == item_id]
        fig.add_trace(go.Scatter(
            x=item_val['date'],
            y=item_val['unit_sales'],
            mode='lines+markers',
            name='Actual Validation Data',
            line=dict(color='green', width=2),
            marker=dict(size=6),
            hovertemplate='<b>Actual</b><br>Date: %{x}<br>Sales: %{y}<extra></extra>'
        ))
    
    # Forecast predictions (red)
    if not predictions.empty:
        item_pred = predictions[predictions['item_nbr'] == item_id]
        fig.add_trace(go.Scatter(
            x=item_pred['date'],
            y=item_pred['unit_sales'],
            mode='lines+markers',
            name='Forecast Predictions',
            line=dict(color='red', width=2, dash='dash'),
            marker=dict(size=6),
            hovertemplate='<b>Forecast</b><br>Date: %{x}<br>Sales: %{y}<extra></extra>'
        ))
    
    # Skip vertical line due to plotly version compatibility issues
    # The different colored lines already clearly separate training/validation/forecast data
    
    # Update layout
    fig.update_layout(
        title=f'Demand Forecast for Item {item_id}',
        xaxis_title='Date',
        yaxis_title='Unit Sales',
        hovermode='x unified',
        showlegend=True,
        height=500,
        template='plotly_dark',
        plot_bgcolor='#0E1117',
        paper_bgcolor='#0E1117'
    )
    
    return fig

def create_model_performance_chart(predictor):
    """Create a chart showing model performance across items"""
    model_info = predictor.get_model_info()
    
    if model_info.empty:
        return None
    
    # Filter out infinite MAPE values
    valid_info = model_info[model_info['mape'] != float('inf')]
    
    if valid_info.empty:
        return None
    
    fig = px.bar(
        valid_info,
        x='item_id',
        y='mape',
        title='Model Performance by Item (Validation MAPE)',
        labels={'mape': 'MAPE (%)', 'item_id': 'Item ID'}
    )
    
    fig.update_layout(
        height=400,
        template='plotly_white',
        showlegend=False
    )
    
    return fig

def calculate_forecast_metrics(val_data, predictions, item_id):
    """Calculate forecast accuracy metrics"""
    item_val = val_data[val_data['item_nbr'] == item_id]
    item_pred = predictions[predictions['item_nbr'] == item_id]
    
    if item_val.empty or item_pred.empty:
        return None
    
    # Merge on date
    merged = item_val.merge(item_pred, on='date', suffixes=('_actual', '_pred'))
    
    if merged.empty:
        return None
    
    actual = merged['unit_sales_actual']
    predicted = merged['unit_sales_pred']
    
    # Calculate metrics
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    
    # Bias (average difference: predicted - actual)
    bias = np.mean(predicted - actual)
    bias_pct = (bias / np.mean(actual)) * 100 if np.mean(actual) > 0 else 0
    
    # MAPE (safe calculation)
    mask = actual > 0.1
    if mask.sum() > 0:
        mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    else:
        mape = float('inf')
    
    # Day-by-day MAPE calculation
    daily_mape = []
    for i in range(len(actual)):
        if actual.iloc[i] > 0.1:
            daily_mape_val = abs((actual.iloc[i] - predicted.iloc[i]) / actual.iloc[i]) * 100
            daily_mape.append(daily_mape_val)
        else:
            daily_mape.append(0)
    
    # Summed MAPE (total predicted vs total actual)
    total_actual = actual.sum()
    total_predicted = predicted.sum()
    summed_mape = abs((total_actual - total_predicted) / total_actual) * 100 if total_actual > 0 else 0
    
    # Accuracy
    accuracy = 100 - mape if mape != float('inf') else 0
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'summed_mape': summed_mape,
        'bias': bias,
        'bias_pct': bias_pct,
        'daily_mape': daily_mape,
        'daily_mape_avg': np.mean(daily_mape) if daily_mape else 0,
        'accuracy': accuracy,
        'total_actual': total_actual,
        'total_predicted': total_predicted,
        'samples': len(merged),
        'dates': merged['date'].tolist()
    }

def main():
    """Main dashboard function"""
    st.title("Multi-Model Demand Forecasting Dashboard")
    st.markdown("Interactive dashboard for item-specific demand forecasting models")
    
    # Load predictor
    predictor = load_multi_model_predictor()
    
    if predictor is None:
        st.stop()
    
    # Load data
    train_data = load_training_data()
    val_data = load_validation_data()
    
    # Sidebar
    st.sidebar.header("Forecast Configuration")
    
            # Get available items
    available_items = list(predictor.models.keys())
    
    if not available_items:
        st.error("No trained models found!")
        st.stop()
    
    # Item selection
    selected_item = st.sidebar.selectbox(
        "Select Item",
        available_items,
        format_func=lambda x: f"Item {x}"
    )
    
    # Forecast horizon
    forecast_days = st.sidebar.slider(
        "Forecast Horizon (days)",
        min_value=7,
        max_value=30,
        value=30,
        step=1
    )
    
    # Auto-generate forecast when item or forecast_days changes
    forecast_key = f"{selected_item}_{forecast_days}"
    if 'forecast_key' not in st.session_state or st.session_state['forecast_key'] != forecast_key:
        with st.spinner(f"Generating {forecast_days}-day forecast for Item {selected_item}..."):
            predictions = predictor.predict_single_item_dashboard(selected_item, forecast_days)
            st.session_state['predictions'] = predictions
            st.session_state['selected_item'] = selected_item
            st.session_state['forecast_days'] = forecast_days
            st.session_state['forecast_key'] = forecast_key
    
    # Also add manual refresh button
    if st.sidebar.button("Refresh Forecast", type="secondary"):
        with st.spinner(f"Regenerating {forecast_days}-day forecast for Item {selected_item}..."):
            predictions = predictor.predict_single_item_dashboard(selected_item, forecast_days)
            st.session_state['predictions'] = predictions
            st.session_state['selected_item'] = selected_item
            st.session_state['forecast_days'] = forecast_days
            st.session_state['forecast_key'] = forecast_key
    
    # Main content
    st.header(f"Forecast for Item {selected_item}")
    
    # Show forecast chart
    if 'predictions' in st.session_state and st.session_state['selected_item'] == selected_item:
        predictions = st.session_state['predictions']
        
        # Create and display chart
        fig = create_forecast_chart(train_data, val_data, predictions, selected_item)
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("Click 'Generate Forecast' to see predictions")
    

    
    # Removed model performance comparison section to focus on individual item analysis
    
    # Model performance (if available)
    if not val_data.empty and 'predictions' in st.session_state:
        col_header, col_info = st.columns([4, 1])
        with col_header:
            st.header("Model Performance")
        with col_info:
            st.markdown(
                '<span title="Individual LightGBM model trained per item using recursive walk-forward testing that conforms to real-world constraints. Each prediction uses only historical data available at forecast time.">ℹ️</span>',
                unsafe_allow_html=True
            )
        
        predictions = st.session_state['predictions']
        metrics = calculate_forecast_metrics(val_data, predictions, selected_item)
        
        if metrics:
            # Top metrics row - Key performance indicators
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                forecast_accuracy = (1 - abs(metrics['total_predicted'] - metrics['total_actual']) / metrics['total_actual']) * 100 if metrics['total_actual'] > 0 else 0
                st.metric("Forecast Accuracy", f"{forecast_accuracy:.1f}%")
            with col2:
                st.metric("Daily MAPE Avg", f"{metrics['daily_mape_avg']:.2f}%")
            with col3:
                st.metric("Bias", f"{metrics['bias']:.1f} units")
            with col4:
                st.metric("Bias %", f"{metrics['bias_pct']:.1f}%")
            
            # Bottom metrics row - Volume and error metrics
            col5, col6, col7, col8 = st.columns(4)
            
            with col5:
                st.metric("Forecast MAE", f"{metrics['mae']:.2f} units")
            with col6:
                st.metric("Total Actual", f"{metrics['total_actual']:.0f} units")
            with col7:
                st.metric("Total Predicted", f"{metrics['total_predicted']:.0f} units")
            with col8:
                # Empty column for better spacing
                st.write("")
            
            # Day-by-day MAPE chart
            if metrics['daily_mape'] and metrics['dates']:
                st.subheader("Day-by-Day MAPE")
                daily_mape_fig = go.Figure()
                daily_mape_fig.add_trace(go.Scatter(
                    x=metrics['dates'],
                    y=metrics['daily_mape'],
                    mode='lines+markers',
                    name='Daily MAPE',
                    line=dict(color='orange', width=2),
                    marker=dict(size=6)
                ))
                daily_mape_fig.update_layout(
                    title='Daily MAPE Over Forecast Period',
                    xaxis_title='Date',
                    yaxis_title='MAPE (%)',
                    height=300,
                    template='plotly_dark',
                    plot_bgcolor='#0E1117',
                    paper_bgcolor='#0E1117'
                )
                st.plotly_chart(daily_mape_fig, use_container_width=True)
            
            # Show forecast details table
            st.subheader("Forecast Details")
            predictions = st.session_state['predictions']
            display_pred = predictions[['date', 'unit_sales']].copy()
            display_pred['date'] = display_pred['date'].dt.strftime('%Y-%m-%d')
            display_pred['unit_sales'] = display_pred['unit_sales'].round(0).astype(int)
            display_pred.columns = ['Date', 'Predicted Sales']
            st.dataframe(display_pred, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("**Multi-Model Forecasting System** | Individual models trained per item for optimal performance")

if __name__ == "__main__":
    main()
