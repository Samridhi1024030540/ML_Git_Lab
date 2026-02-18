import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
# from sklearn.preprocessing import StandardScaler

# Create sample dataset manually
data = {
    "Size": [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800, 3000, 3200],
    "Price": [200000, 240000, 300000, 360000, 400000, 440000, 500000, 560000, 600000, 640000]
}

df = pd.DataFrame(data)

# Features and target
X = df[["Size"]]
y = df["Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)

# Train (Decision Tree model)
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# Train model (Linear Regression)
# model = LinearRegression()
# model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Print accuracy
print("R2 Score:", r2_score(y_test, predictions))
