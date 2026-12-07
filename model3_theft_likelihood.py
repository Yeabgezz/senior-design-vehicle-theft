import pandas as pd
import numpy as np
import car_data
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import datetime

# Step 1: Load the dataset
car_df = car_data.cars
car_df['make_model'] = car_df['manufacturer'] + ' ' + car_df['model']

# Step 2: Preprocess the data
car_df = car_df.drop(columns=['source', 'title', 'location', 'kbb_price', 'price_difference', 'fraudulent', 'risk_level', 'model_frequency', 'model_short', 'high_risk'])

# One-hot encode categorical variables
car_df = pd.get_dummies(car_df, columns=['manufacturer', 'model'])

# Scale the data
scaler = StandardScaler()
X = scaler.fit_transform(car_df.drop(['make_model'], axis=1))

# Step 3: Cluster the data
kmeans = KMeans(n_clusters=5, random_state=42)  # You can adjust the number of clusters
car_df['cluster'] = kmeans.fit_predict(X)

# Step 4: Analyze the clusters
cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)  # Scale back to original values
cluster_df = pd.DataFrame(cluster_centers, columns=car_df.drop(['make_model', 'cluster'], axis=1).columns)

# Save cluster centers with today's date in the filename
today = datetime.datetime.today().strftime('%Y-%m-%d')
cluster_df.to_csv(f'cluster_centers_{today}.csv', index=False)
print(f'Cluster centers have been saved to cluster_centers_{today}.csv')

# Save clustered data with today's date in the filename
car_df.to_csv(f'clustered_data_{today}.csv', index=False)
print(f'Clustered data has been saved to clustered_data_{today}.csv')

