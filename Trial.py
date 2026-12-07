import json
import pandas as pd
import difflib
import re
import datetime
import requests
from bs4 import BeautifulSoup
from pymongo import MongoClient

# Function to read car manufacturers and models from MongoDB
def read_names_from_mongodb(collection, field):
    cursor = collection.find({}, {field: 1, '_id': 0})
    return [item[field] for item in cursor]

# Function to scrape KKB for car price
def scrape_kkb_price(make, model, year):
    # Construct the search URL for KKB
    search_url = f'https://www.kbb.com/{make.lower()}/{model.lower()}/{year}/'
    
    # Make a request to the KKB website
    response = requests.get(search_url)

    # Check if the request was successful (status code 200)
    if response.status_code == 200:
        # Parse the HTML content
        soup = BeautifulSoup(response.content, 'html.parser')

        # Extract the price element from the HTML
        price_element = soup.find('span', class_='js-vehicle-base-price')

        # Check if the price element is found
        if price_element:
            return price_element.get_text(strip=True)
        else:
            return 'N/A'  # Return 'N/A' if the price element is not found
    else:
        print(f"Failed to fetch data from KKB for {make} {model} {year}")
        return 'N/A'

# Replace this with your MongoDB Atlas connection string
atlas_connection_string = "mongodb+srv://<username>:<password>@<cluster>/"
client = MongoClient(atlas_connection_string)
db = client['your_database_name']  # Update with your MongoDB database name
collection = db['scraped_raw']  # Update with your MongoDB collection name

# Read car manufacturers and models from MongoDB
car_manufacturers = read_names_from_mongodb(collection, 'car_manufacturers')
car_models = read_names_from_mongodb(collection, 'car_models')

# Create a DataFrame to organize the data
output_data = []

for item in collection.find({}):
    title = item.get('title', 'N/A')
    car_manufacturer = extract_car_make(title, car_manufacturers)
    car_models_column = fill_car_models(title)
    car_year = extract_car_year(title)

    # Scrape KKB for car price
    car_price = scrape_kkb_price(car_manufacturer, car_models_column, car_year)

    output_data.append({
        'Title': title,
        'Car_Manufacturer': car_manufacturer,
        'Year': car_year,
        'Car_Models': car_models_column,
        'Price': item['price'],
        'KKB_Price': car_price,
        'Location': item['location'],
        'Odometer': item['odometer'],
        'Link': item['link'],
    })

# Creating DataFrame
df = pd.DataFrame(output_data)

# Writing the DataFrame to a CSV file with specified formatting
csv_file_path = 'output.csv'
df.to_csv(csv_file_path, index=False, float_format='%20.2f', na_rep='N/A', columns=['Title', 'Car_Manufacturer', 'Year', 'Car_Models', 'Price', 'KKB_Price', 'Location', 'Odometer', 'Link'])

print(f"Selected items written to {csv_file_path}")
