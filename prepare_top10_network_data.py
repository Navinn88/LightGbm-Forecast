#!/usr/bin/env python3
"""
Prepare network-wide data for top 10 items with last 30 days held out for validation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def prepare_top10_network_data():
    """Prepare network-wide aggregated data for top 10 items"""
    
    print("🔄 PREPARING TOP 10 ITEMS NETWORK DATA")
    print("="*50)
    
    # Load original training data
    print("Loading original training data...")
    train = pd.read_csv('train.csv', parse_dates=['date'])
    print(f"Original data: {train.shape[0]:,} records")
    print(f"Date range: {train.date.min().date()} to {train.date.max().date()}")
    
    # Top 10 items by network sales
    top_10_items = [1503844, 1047679, 1473474, 364606, 819932, 1463992, 807493, 265559, 502331, 314384]
    print(f"\nFiltering to top 10 items: {top_10_items}")
    
    # Filter to top 10 items
    filtered_data = train[train['item_nbr'].isin(top_10_items)].copy()
    print(f"Filtered data: {filtered_data.shape[0]:,} records")
    
    # Aggregate network-wide by item and date
    print("\n🌐 Aggregating network-wide by item and date...")
    network_data = filtered_data.groupby(['item_nbr', 'date']).agg({
        'unit_sales': 'sum',           # Total network sales
        'onpromotion': 'sum',          # Total stores with promotions  
        'store_nbr': 'count',          # Number of stores selling this item
        'id': 'first'                  # Keep first ID for reference
    }).reset_index()
    
    # Rename columns for clarity
    network_data.rename(columns={
        'store_nbr': 'num_stores_selling',
        'onpromotion': 'total_stores_on_promo'
    }, inplace=True)
    
    # Add network identifier
    network_data['store_nbr'] = 'NETWORK'
    network_data['target'] = network_data['unit_sales']  # Create target column
    
    print(f"Network aggregated data: {network_data.shape[0]:,} records")
    print(f"Items: {network_data['item_nbr'].nunique()}")
    print(f"Date range: {network_data['date'].min().date()} to {network_data['date'].max().date()}")
    
    # Identify the last 30 days for validation (model never sees this)
    max_date = network_data['date'].max()
    validation_start = max_date - timedelta(days=29)  # Last 30 days
    
    print(f"\n📅 VALIDATION SPLIT:")
    print(f"Last 30 days (validation): {validation_start.date()} to {max_date.date()}")
    
    # Split into training and validation
    train_data = network_data[network_data['date'] < validation_start].copy()
    validation_data = network_data[network_data['date'] >= validation_start].copy()
    
    print(f"Training data: {train_data.shape[0]:,} records (model sees this)")
    print(f"Validation data: {validation_data.shape[0]:,} records (model never sees this)")
    
    # Add time features to both datasets
    for df in [train_data, validation_data]:
        df['time_idx'] = (df['date'] - df['date'].min()).dt.days
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek
        df['day_of_year'] = df['date'].dt.dayofyear
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['quarter'] = df['date'].dt.quarter
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Save datasets
    train_data.to_csv('top10_network_train.csv', index=False)
    validation_data.to_csv('top10_network_validation.csv', index=False)
    network_data.to_csv('top10_network_full.csv', index=False)
    
    print(f"\n💾 FILES SAVED:")
    print(f"  top10_network_train.csv: {train_data.shape[0]:,} records (training)")
    print(f"  top10_network_validation.csv: {validation_data.shape[0]:,} records (validation)")
    print(f"  top10_network_full.csv: {network_data.shape[0]:,} records (complete)")
    
    # Summary statistics
    print(f"\n📊 SUMMARY STATISTICS:")
    for item in top_10_items:
        item_data = network_data[network_data['item_nbr'] == item]
        item_train = train_data[train_data['item_nbr'] == item]
        item_val = validation_data[validation_data['item_nbr'] == item]
        
        print(f"Item {item}:")
        print(f"  Total records: {len(item_data)}")
        print(f"  Train: {len(item_train)} days | Val: {len(item_val)} days")
        print(f"  Avg daily sales: {item_data['unit_sales'].mean():,.0f}")
        print(f"  Avg stores selling: {item_data['num_stores_selling'].mean():.0f}")
    
    return train_data, validation_data, network_data

if __name__ == "__main__":
    train_data, validation_data, network_data = prepare_top10_network_data()
    print("\n✅ Data preparation complete!")
    print("🎯 Ready to update dashboard with real top 10 items data!")
