import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def preprocess_data(df):
    df = df.copy()
    
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    
    if 'diagnosis' in df.columns:
        target_col = 'diagnosis'
    else:
        target_col = df.columns[1]
    
    le = LabelEncoder()
    y = le.fit_transform(df[target_col])
    
    X = df.drop(columns=[target_col])
    
    X = X.select_dtypes(include=[np.number])
    
    X = X.fillna(X.mean())
    
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, scaler, le

