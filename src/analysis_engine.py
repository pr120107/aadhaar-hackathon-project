import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def calculate_migration_pressure(df):
    """
    Logic: If a district has very high Demographic Updates (Address Changes)
    but low fresh Enrolments (0-5 age), it implies inward migration.
    """
    # Avoid division by zero
    df['total_enrolment'] = df['age_0_5'] + df['age_5_17'] + df['age_18_greater']
    df['total_demo_update'] = df['demo_age_5_17'] + df['demo_age_17']
    
    # Metric: Migration Pressure Index
    # We add 1 to denominator to avoid infinity errors
    df['migration_index'] = df['total_demo_update'] / (df['total_enrolment'] + 1)
    
    # Return top 10 districts by migration pressure
    hotspots = df.groupby(['state', 'district'])[['migration_index', 'total_demo_update']].mean().sort_values('migration_index', ascending=False).head(10)
    return hotspots

def predict_biometric_demand(df, district_name):
    """
    Predicts Biometric Update load (Mandatory updates) for the next time period.
    """
    district_data = df[df['district'] == district_name].sort_values('date')
    
    # We need at least a few data points to predict
    if len(district_data) < 2:
        return 0
        
    # Prepare data for ML
    district_data['time_idx'] = np.arange(len(district_data))
    
    # Target: Bio Updates for children (5-17 is the key mandatory group)
    y = district_data['bio_age_5_17'] + district_data['bio_age_17']
    X = district_data[['time_idx']]
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict next step
    next_step = [[len(district_data) + 1]]
    prediction = model.predict(next_step)[0]
    
    return max(0, int(prediction))