import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

try:
    data = pd.read_csv('Dataset.csv')  # Your file name has a space before .csv
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: Dataset file not found. Please ensure 'Dataset .csv' is in the correct directory.")
    exit()

print(data.head())

print("\nMissing values in each column:\n", data.isnull().sum())

data.ffill(inplace=True)

if 'Aggregate rating' not in data.columns:
    print("Error: Required column 'Aggregate rating' is missing from the dataset.")
    exit()

X = data.drop(['Restaurant Name', 'Aggregate rating'], axis=1, errors='ignore')
y = data['Aggregate rating']

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color='blue')
plt.xlabel("Actual Ratings")
plt.ylabel("Predicted Ratings")
plt.title("Actual vs Predicted Ratings")
plt.grid(True)
plt.show()

