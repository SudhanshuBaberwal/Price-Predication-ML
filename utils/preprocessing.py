import pandas as pd

def clean_data(df):
    df = df.copy()

    # Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'])

    # Extract numeric features
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['day'] = df['Date'].dt.day

    # Drop original Date column
    df = df.drop(columns=['Date'])

    # Convert categorical to numeric
    df = pd.get_dummies(df, columns=['Centre_Name'])

    # Drop missing values
    df = df.dropna()

    return df


def split_features_target(df, target_col):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y