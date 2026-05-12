import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("AB_NYC_2019.csv")

# Select important columns
df = df[[
    "price",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "availability_365",
    "room_type",
    "neighbourhood_group"
]]

# Remove missing values
df = df.dropna()

# Convert text columns into numbers
df = pd.get_dummies(
    df,
    columns=["room_type", "neighbourhood_group"],
    drop_first=True
)

# Features (inputs)
X = df.drop("price", axis=1)

# Target (output)
y = df["price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", round(mae, 2))

# -------------------------------
# Predict New Airbnb Listing
# -------------------------------

new_listing = pd.DataFrame([{
    "minimum_nights": 3,
    "number_of_reviews": 45,
    "reviews_per_month": 1.2,
    "availability_365": 200,

    "room_type_Private room": 0,
    "room_type_Shared room": 0,

    "neighbourhood_group_Brooklyn": 0,
    "neighbourhood_group_Manhattan": 1,
    "neighbourhood_group_Queens": 0,
    "neighbourhood_group_Staten Island": 0
}])

predicted_price = model.predict(new_listing)

print("Predicted Airbnb Price: $", round(predicted_price[0], 2))

# -------------------------------
# Visualization
# -------------------------------

plt.scatter(y_test, predictions)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Airbnb Prices")

plt.show()