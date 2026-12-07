import pandas as pd
from pymongo import MongoClient
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import urllib.parse

# MongoDB Atlas connection string
connection_string = 'mongodb+srv://<username>:<password>@<cluster>/'

# Connect to MongoDB Atlas
client = MongoClient(connection_string)

# Access the 'scrape' database
database_name = 'scrape'
db = client[database_name]

# Access the 'scraped_raw' collection
collection_name = 'scraped_raw'
collection = db[collection_name]

# Fetch data from MongoDB
vehicle_data = collection.find()

# Convert data to DataFrame
vehicle_df = pd.DataFrame(vehicle_data)

# Preprocessing
vehicle_df['price'] = vehicle_df['price'].apply(lambda x: urllib.parse.unquote(x))
vehicle_df['price'] = vehicle_df['price'].str.replace(',', '').str.replace('$', '').astype(float)
vehicle_df['odometer'] = vehicle_df['odometer'].str.replace('K miles', '').astype(float)
vehicle_df['year'] = vehicle_df['title'].str.extract(r'(\d{4})').astype(float)
vehicle_df.drop(['_id', 'source', 'scraper-version', 'scrape-date', 'title', 'link'], axis=1, inplace=True)

# Train-test split
X = vehicle_df[['price', 'odometer', 'year']]
y = vehicle_df['likelihood_of_theft']  # Assuming this column exists in the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
random_forest_model = RandomForestClassifier()
random_forest_model.fit(X_train, y_train)

# Predictions
y_pred = random_forest_model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Output predictions to CSV
predictions_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
predictions_df.to_csv('vehicle_theft_predictions.csv', index=False)

# Plot predictions
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Likelihood of Theft')
plt.ylabel('Predicted Likelihood of Theft')
plt.title('Actual vs Predicted Likelihood of Vehicle Theft')
plt.show()
