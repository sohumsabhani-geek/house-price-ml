from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model/model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        area = float(request.form['area'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])

        total_rooms = bedrooms + bathrooms

        features = pd.DataFrame([[area, bedrooms, bathrooms, total_rooms]],
                                columns=['GrLivArea', 'BedroomAbvGr', 'FullBath', 'TotalRooms'])

        prediction = model.predict(features)
        price = int(prediction[0])

        return render_template("index.html",
                               prediction_text=f"Predicted Price: ₹{price}")

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)