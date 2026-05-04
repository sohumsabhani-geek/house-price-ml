import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

df = pd.read_csv("data/train.csv")

df['TotalRooms'] = df['BedroomAbvGr'] + df['FullBath']

df = df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'TotalRooms', 'SalePrice']]
df = df.dropna()

X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'TotalRooms']]
y = df['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Training Accuracy:", model.score(X_train, y_train))
print("Testing Accuracy:", model.score(X_test, y_test))

joblib.dump(model, "model/model.pkl")

print("Model trained and saved!")