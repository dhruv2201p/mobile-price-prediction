# 📱 Mobile Price Prediction

A machine learning project that predicts the price of mobile phones based on their specifications using **XGBoost Regression**.

## 🚀 Project Overview

This project uses mobile phone specifications such as brand, model, display, camera, network, battery, RAM, and storage to predict the estimated mobile price in INR.

The project includes:

* Data preprocessing
* Exploratory data analysis
* Feature encoding
* XGBoost regression
* Hyperparameter optimization using Optuna
* Model evaluation
* Streamlit web application
* Mobile price prediction

## 🧠 Machine Learning Model

The final model used in this project is:

**XGBoost Regressor**

The model was optimized using **Optuna**.

### Best Parameters

```text
n_estimators = 604
learning_rate = 0.2163584864266884
max_depth = 6
subsample = 0.7411466087714155
colsample_bytree = 0.7347822388561307
gamma = 1.5910116137323707
reg_alpha = 1.8364640919194297
reg_lambda = 5.181139281043985
```

### Model Performance

```text
R² Score ≈ 0.8793
```

The R² score indicates that the model explains approximately **87.9% of the variation in mobile prices** on the evaluated test data.

## 📊 Features

The model uses features including:

* OEM / Brand
* Model
* Network support
* Launch status
* Body weight
* Display size
* Camera specifications
* 2G / 3G / 4G / 5G
* Launch year
* SIM features
* Display technology
* Screen resolution
* PPI
* Bluetooth version
* USB type
* Fingerprint sensor
* Gyroscope
* Accelerometer
* Proximity sensor
* Compass
* Video resolution
* Video FPS
* Battery capacity
* Removable battery
* Storage
* RAM

## 🔧 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Optuna
* Streamlit
* Pickle

## 📁 Project Structure

```text
MobilePricePrediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── preprocessed_mobile.csv
│   ├── best_xgboost_model.pkl
│   ├── encoder.pkl
│   └── feature_columns.pkl
│
└── ...
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/dhruv2201p/mobile-price-prediction.git
```

Go to the project directory:

```bash
cd mobile-price-prediction
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

## 🖥️ Streamlit Application

The application allows users to:

1. Select a mobile **brand**.
2. Select a **model** dynamically based on the selected brand.
3. Automatically fill the phone's existing specifications.
4. Edit individual specifications if required.
5. Click **Predict Mobile Price**.
6. View the predicted price in INR.

## ☁️ Deployment

The application can be deployed using **Render**.

### Build Command

```bash
pip install -r requirements.txt
```

### Start Command

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## 📌 Important Files

`best_xgboost_model.pkl`
→ Contains the trained XGBoost model.

`encoder.pkl`
→ Contains the trained OneHotEncoder used for categorical features.

`feature_columns.pkl`
→ Stores the feature columns used during model training so that prediction input has the same structure as the training data.

`preprocessed_mobile.csv`
→ Contains the preprocessed mobile phone dataset used by the application for dropdowns and auto-filled specifications.

## 👨‍💻 Author

**Dhruv Katharotiya**

---

### 📜 License

This project is intended for educational and project purposes.
