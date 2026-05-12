import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("AB_NYC_2019.csv")

# Select columns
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

# Convert categorical columns
df = pd.get_dummies(
    df,
    columns=["room_type", "neighbourhood_group"],
    drop_first=True
)

# Features and target
X = df.drop("price", axis=1)
y = df["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("🏡 Airbnb Price Predictor")

st.write("Enter Airbnb listing details")

minimum_nights = st.slider("Minimum Nights", 1, 30, 3)
number_of_reviews = st.slider("Number of Reviews", 0, 500, 50)
reviews_per_month = st.slider("Reviews Per Month", 0.0, 10.0, 1.0)
availability_365 = st.slider("Availability (days/year)", 0, 365, 200)

room_type = st.selectbox(
    "Room Type",
    ["Entire home/apt", "Private room", "Shared room"]
)

neighbourhood = st.selectbox(
    "Neighbourhood",
    ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
)

# Create input data
input_data = {
    "minimum_nights": minimum_nights,
    "number_of_reviews": number_of_reviews,
    "reviews_per_month": reviews_per_month,
    "availability_365": availability_365,

    "room_type_Private room": 1 if room_type == "Private room" else 0,
    "room_type_Shared room": 1 if room_type == "Shared room" else 0,

    "neighbourhood_group_Brooklyn": 1 if neighbourhood == "Brooklyn" else 0,
    "neighbourhood_group_Manhattan": 1 if neighbourhood == "Manhattan" else 0,
    "neighbourhood_group_Queens": 1 if neighbourhood == "Queens" else 0,
    "neighbourhood_group_Staten Island": 1 if neighbourhood == "Staten Island" else 0,
}

input_df = pd.DataFrame([input_data])

# Prediction
prediction = model.predict(input_df)

# Display result
st.subheader("Predicted Airbnb Price")

st.success(f"${prediction[0]:.2f} per night")