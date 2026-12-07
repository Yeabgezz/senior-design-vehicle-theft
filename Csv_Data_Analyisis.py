import pandas as pd
import numpy as np
import re
import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Function to load the dataset from a CSV file
def load_data(file_path):
    data = pd.read_csv(file_path)
    return data

# Function to drop unnecessary columns from the dataset
def drop_unnecessary_columns(data):
    unnecessary_columns = ['_id', 'source', 'scraper-version', 'scrape-date', 'link', 'images/23', 'images/24', 'images/25', 'images/26']
    existing_columns = set(data.columns)
    columns_to_drop = list(existing_columns.intersection(unnecessary_columns))
    data = data.drop(columns=columns_to_drop, errors='ignore')
    return data

# Function to clean the dataset by handling missing values and converting data types
def clean_data(data):
    data = data.dropna()

    # Use .loc to avoid SettingWithCopyWarning
    data.loc[:, 'odometer'] = data['odometer'].apply(lambda x: int(re.search(r'\d+', str(x)).group(0)) if re.search(r'\d+', str(x)) else None)
    data.loc[:, 'year'] = data['title'].str.extract(r'(\d{4})')
    data['year'].fillna(-1, inplace=True)
    data = data.astype({'year': 'int', 'odometer': 'int'})
    data['age'] = datetime.date.today().year - data['year']
    return data

# Function to filter the dataset based on specified criteria
def filter_data(data):
    data = data[data['year'] >= 2005]
    data = data[data['odometer'] <= 300]
    data['price'] = pd.to_numeric(data['price'].replace('[\$,]', '', regex=True), errors='coerce')
    data['price'].fillna(-1, inplace=True)
    data['price'] = data['price'].astype(int)
    data = data[(data['price'] <= 100000) & (data['price'] >= 1000)]
    return data

# Function to preprocess data for machine learning tasks
def preprocess_data(data):
    features = ['year', 'odometer']
    target = 'price'
    train_data, test_data = train_test_split(data[features + [target]], test_size=0.2, random_state=42)
    scaler = StandardScaler()
    train_data.loc[:, features] = scaler.fit_transform(train_data[features])
    test_data.loc[:, features] = scaler.transform(test_data[features])
    return train_data, test_data

# Function to detect anomalies in the dataset using Isolation Forest
def detect_anomalies(train_data, test_data):
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(train_data[['year', 'odometer']])
    test_data['anomaly_score'] = model.decision_function(test_data[['year', 'odometer']])
    threshold = -0.2
    test_data['anomaly'] = test_data['anomaly_score'] < threshold
    return test_data

# Function to save the DataFrame to a new CSV file in the same folder as the script
def save_to_csv(output_data, output_file_name='output_data.csv'):
    output_file_path = f"./{output_file_name}"  # Save in the same folder as the script
    output_data.to_csv(output_file_path, index=False)

# Function to create a new DataFrame with the required columns
def create_output_dataframe(data):
    # Use .copy() to create a copy of the DataFrame
    data = data.copy()

    # Select the required columns from the original 'data' DataFrame
    columns_to_select = ['_id', 'source', 'scraper-version', 'scrape-date', 'title', 'price', 'location', 'odometer', 'link']
    
    # Ensure the selected columns exist in the DataFrame
    if all(col in data.columns for col in columns_to_select):
        output_data = data[columns_to_select].copy()
    else:
        raise KeyError(f"Some columns in {columns_to_select} are not present in the DataFrame.")

    return output_data

# Main function to execute the entire process
def main():
    # Load the data from the CSV file
    file_path = 'data.csv'
    data = load_data(file_path)

    # Drop unnecessary columns from the dataset
    data = drop_unnecessary_columns(data)

    # Clean the data by handling missing values and converting data types
    data = clean_data(data)

    # Filter the data based on specified criteria
    data = filter_data(data)

    # Preprocess data for machine learning tasks
    train_data, test_data = preprocess_data(data)

    # Detect anomalies in the dataset using Isolation Forest
    test_data = detect_anomalies(train_data, test_data)

    # Create a new DataFrame with the required columns
    output_data = create_output_dataframe(test_data)

    # Save the resulting DataFrame to a new CSV file
    save_to_csv(output_data, output_file_name='output_data.csv')

if __name__ == '__main__':
    main()
