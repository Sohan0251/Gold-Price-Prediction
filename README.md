# Gold Price Prediction

A machine learning-based Gold Price Dashboard built using Python and Streamlit. It displays historical gold prices, fetches the latest gold price through the Metals.Dev API, and predicts the next day's gold price using a Linear Regression model.

## Features

- **Live Gold Price:** Fetches the current gold price in INR per gram using the Metals.Dev API.
- **Price Prediction:** Predicts the next day's gold price using a trained Linear Regression model.
- **Trend Analysis:** Shows whether the predicted price is expected to rise or fall.
- **Historical Price Chart:** Displays historical and current gold prices using Plotly.
- **Interactive Dashboard:** Provides a dark-themed dashboard with current price and prediction metrics.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Joblib
- Metals.Dev API

## Machine Learning Model

The project uses a Linear Regression model.

- **Input:** Current gold price.
- **Target:** Next day's gold price.
- **Dataset:** Historical gold prices stored in `GoldPrice.csv`.
- **Training:** The dataset is split into 80% training and 20% testing data.
- **Evaluation:** Mean Absolute Error (MAE) and R² score.
- **Model Storage:** The trained model is saved as `gold_price_model.pkl` using Joblib.

### Train the Model

To train the model again, run:

```bash
python train_model.py
```

This trains the Linear Regression model, evaluates its performance, and saves the updated model.

## Project Structure

```text
GoldPricePrediction/
│
├── app.py
├── train_model.py
├── GoldPrice.csv
├── gold_price_model.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/GoldPricePrediction.git
cd GoldPricePrediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Metals.Dev API

Open `app.py` and enter your own Metals.Dev API key in the API URL.

```python
"?api_key=ENTER_YOUR_METALS_DEV_API_KEY_HERE"
```

Get an API key from [Metals.Dev](https://metals.dev/).

### 5. Run the Application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Important Notes

- An active Metals.Dev API key is required to fetch live gold prices.
- The historical dataset and trained model must be present in the project directory.
- Predictions are based on a simple Linear Regression model and should not be considered guaranteed future prices.
- The model uses only the current gold price as its input feature.

## Author

Sohan Rahul Patil