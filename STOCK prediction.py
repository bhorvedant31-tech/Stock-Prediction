import yfinance as yf
import pandas as pd

# Download stock data
data = yf.download("AAPL", start="2020-01-01", end="2025-01-01")

print(data.head())

# Keep useful columns
data = data[['Open', 'High', 'Low', 'Volume', 'Close']]

# Create target (next day's closing price)
data['Target'] = data['Close'].shift(-1)

# Remove last row with NaN target
data = data.dropna()

X = data[['Open', 'High', 'Low', 'Volume']]
y = data['Target']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)


predictions = model.predict(X_test)

print(predictions[:5])
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))
plt.plot(y_test.values, label='Actual Price')
plt.plot(predictions, label='Predicted Price')
plt.legend()
plt.title("Stock Price Prediction")
plt.show()
latest_data = X.iloc[-1:].values

tomorrow_price = model.predict(latest_data)

print("Predicted next day closing price:", tomorrow_price[0])