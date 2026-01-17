import pandas as pd
import glob
import os

def load_and_clean_data(folder_path='data'):
    """
    Scans the data folder, identifies file types by name,
    cleans column headers, and creates 3 master datasets.
    """
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    if not all_files:
        st.error("No files found in 'data/' folder!")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    enrol_list = []
    demo_list = []
    bio_list = []

    print("🔄 Processing files...")

    for filename in all_files:
        try:
            df = pd.read_csv(filename)
            
            # 1. Normalize Column Names (lowercase, remove spaces)
            df.columns = df.columns.str.strip().str.lower()
            
            # 2. Fix specific column anomalies (removing trailing underscores)
            # Example: 'bio_age_17_' becomes 'bio_age_17'
            df.columns = [col.rstrip('_') for col in df.columns]

            # 3. Categorize based on filename
            fname_clean = os.path.basename(filename).lower()
            
            if 'enrolment' in fname_clean:
                enrol_list.append(df)
            elif 'demographic' in fname_clean:
                demo_list.append(df)
            elif 'biometric' in fname_clean:
                bio_list.append(df)
                
        except Exception as e:
            print(f"Error reading {filename}: {e}")

    # Concatenate all parts
    df_enrol = pd.concat(enrol_list, ignore_index=True) if enrol_list else pd.DataFrame()
    df_demo = pd.concat(demo_list, ignore_index=True) if demo_list else pd.DataFrame()
    df_bio = pd.concat(bio_list, ignore_index=True) if bio_list else pd.DataFrame()

    # Convert Date Columns to DateTime (Handling DD/MM/YYYY)
    for df in [df_enrol, df_demo, df_bio]:
        if not df.empty and 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')

    return df_enrol, df_demo, df_bio

def get_master_dataframe():
    """
    Merges Enrolment, Demo, and Bio data into a single view 
    grouped by Date, State, District, and Pincode.
    """
    e, d, b = load_and_clean_data()

    if e.empty: return pd.DataFrame() # Safety check

    # Group by location/date to handle duplicate pincode entries if any
    group_cols = ['date', 'state', 'district', 'pincode']
    
    e_grouped = e.groupby(group_cols).sum().reset_index()
    d_grouped = d.groupby(group_cols).sum().reset_index()
    b_grouped = b.groupby(group_cols).sum().reset_index()

    # Merge Everything
    merged = pd.merge(e_grouped, d_grouped, on=group_cols, how='outer', suffixes=('_enrol', '_demo'))
    merged = pd.merge(merged, b_grouped, on=group_cols, how='outer')
    
    # Fill NaNs with 0 (e.g. if a district had enrolments but no updates that day)
    merged.fillna(0, inplace=True)
    
    return merged