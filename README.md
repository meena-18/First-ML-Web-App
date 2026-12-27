# Titanic Survival Prediction – ML Web App

## Project Overview
An interactive Machine Learning web application built using Python and Streamlit to predict the estimated survival probability of Titanic passengers.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Seaborn
- Matplotlib

## Machine Learning Model
- Algorithm: Decision Tree Classifier
- Dataset: Titanic dataset
- Features:
  - Passenger Class
  - Sex
  - Age
  - Ticket Fare
- Target: Survival (0 = No, 1 = Yes)

## Project Workflow
1. Load the Titanic dataset.
2. Clean and preprocess the data.
3. Split the dataset into training and testing sets.
4. Train a Decision Tree model.
5. Evaluate model performance.
6. Save the trained model using Joblib.
7. Build an interactive Streamlit application.
8. Generate real-time predictions.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```text
First-ML-Web-App/
│
├── train_model.ipynb
├── model.joblib
├── app.py
├── requirements.txt
└── README.md
```

## Disclaimer
This project is developed for educational purposes using historical Titanic passenger data. Predictions are estimates and not guarantees.