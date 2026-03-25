import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

st.title("Regression Model Comparison App")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv("task1_dataset.csv")

    st.write("Dataset Preview")
    st.dataframe(df.head())

    # Handle missing values
    df = df.fillna(df.mean(numeric_only=True))

    # Drop date column if exists
    if "date" in df.columns:
        df = df.drop("date", axis=1)

    # Encode categorical columns
    categorical_cols = df.select_dtypes(include="object").columns
    df = pd.get_dummies(df, columns=categorical_cols, dtype=int)

    # Scaling
    scaler = MinMaxScaler()
    df[df.columns] = scaler.fit_transform(df[df.columns])

    # Split features and target
    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor(),
        "Ridge": Ridge(),
        "Lasso": Lasso()
    }

    results = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_acc = r2_score(y_train, train_pred)
        test_acc = r2_score(y_test, test_pred)

        results.append([name, train_acc, test_acc])

    result_df = pd.DataFrame(
        results,
        columns=["Model", "Training Accuracy", "Testing Accuracy"]
    )

    st.subheader("Model Accuracy Comparison")
    st.dataframe(result_df)