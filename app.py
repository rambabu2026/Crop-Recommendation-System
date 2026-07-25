from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model/crop_model.pkl")

crop_images = {
    "apple": "apple.jpg",
    "banana": "banana.jpg",
    "coffee": "coffee.jpg",
    "cotton": "cotton.webp",
    "maize": "maize.webp",
    "mango": "mango.jpg",
    "rice": "rice.webp",
    "wheat": "wheat.jpg"
}

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    image = None
    confidence = None
    error = None
    
    if request.method == "POST":

        try:
            N = float(request.form["N"])
            P = float(request.form["P"])
            K = float(request.form["K"])
            temperature = float(request.form["temperature"])
            humidity = float(request.form["humidity"])
            ph = float(request.form["ph"])
            rainfall = float(request.form["rainfall"])

            features = [[
                N,
                P,
                K,
                temperature,
                humidity,
                ph,
                rainfall
            ]]

            prediction = model.predict(features)[0]

            confidence = round(
                max(model.predict_proba(features)[0]) * 100,
                2
            )

            image = crop_images.get(
                prediction.lower(),
                "default.png"
            )

        except Exception as e:
            print(e)  # Debugging ke liye
            error = "Please enter valid values."
        

    return render_template(
        "index.html",
        prediction=prediction,
        image=image,
        confidence=confidence,
        error=error
    )
    
if __name__ == "__main__":
    app.run(debug=True)