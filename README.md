🚀 Features

Data preprocessing and normalization

Interactive stock price visualization using Plotly

Feature engineering with trading window (next-day target prediction)

Ridge Regression model for baseline prediction

LSTM-based deep learning model for time-series forecasting

Model evaluation and prediction visualization

🛠️ Tech Stack

Python

Pandas & NumPy

Matplotlib & Plotly

Scikit-learn

TensorFlow / Keras

Google Colab

📊 Workflow
1️⃣ Data Preparation

Loaded stock price and volume datasets

Sorted data by date

Handled missing values

Normalized features using MinMaxScaler

2️⃣ Machine Learning Model

Created next-day prediction target

Split dataset (65% training, 35% testing)

Trained Ridge Regression model

Evaluated using R² score

Visualized actual vs predicted prices

3️⃣ Deep Learning Model (LSTM)

Created time-series sequences

Reshaped data for LSTM input

Built 3-layer LSTM architecture with Dropout

Trained for 20 epochs

Compared predicted vs actual prices

🧠 Models Used

Ridge Regression (Linear model with L2 regularization)

LSTM (Long Short-Term Memory) Neural Network for time-series forecasting

📈 Output

Interactive stock trend visualization

Actual vs Predicted comparison plots

Performance metrics (R² score)
