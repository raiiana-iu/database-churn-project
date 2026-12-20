import streamlit as st
import pandas as pd
import joblib
import json

from sqlalchemy import text
from database import engine


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load the previously trained machine learning model
model = joblib.load("models/churn_model.pkl")

with open("models/metrics.json", "r") as file:
    metrics = json.load(file)

# Retrieve all customers from PostgreSQL
df = pd.read_sql(
    "SELECT * FROM customers ORDER BY customer_id",
    engine
)

 
st.sidebar.title("Churn Prediction")
st.sidebar.caption("Database & Machine Learning")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Model Performance",
        "Make Prediction",
        "Prediction History"
    ]
)

st.sidebar.divider()
st.sidebar.success("PostgreSQL Connected")
st.sidebar.info("Model: Random Forest")

# PAGE 1:DASHBOARD
if page == "Dashboard":

    st.title("Customer Churn Dashboard")
    st.caption("Customer analytics powered by PostgreSQL")

    total = len(df)
    active = int((df["churn"] == "No").sum())
    churned = int((df["churn"] == "Yes").sum())
    churn_rate = churned / total * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total)
    col2.metric("Retained Customers", active)
    col3.metric("Churned Customers", churned)
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Distribution")
        st.bar_chart(df["churn"].value_counts())

    with right:
        st.subheader("Churn by Contract Type")

        contract_data = pd.crosstab(
            df["contract"],
            df["churn"]
        )

        st.bar_chart(contract_data)

    st.subheader("Average Monthly Charges")

    charges = df.groupby(
        "churn"
    )["monthly_charges"].mean()

    st.bar_chart(charges)

    st.subheader("Customer Database")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

# PAGE 2:MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("Model Performance")
    st.caption("Random Forest Classification Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    col4.metric(
        "F1-score",
        f"{metrics['f1_score']:.2%}"
    )

    st.divider()

    st.subheader("System Performance")

    col1, col2 = st.columns(2)

    col1.metric(
        "Database Query Time",
        f"{metrics['query_time']:.4f} s"
    )

    col2.metric(
        "Model Training Time",
        f"{metrics['training_time']:.4f} s"
    )

    st.subheader("Confusion Matrix")

    matrix = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"]
    )

    st.dataframe(
        matrix,
        use_container_width=True
    )

    st.subheader("Evaluation Metrics")

    metric_data = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score"
        ],
        "Score": [
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"]
        ]
    })

    st.bar_chart(
        metric_data.set_index("Metric")
    )

# PAGE 3:MAKE PREDICTION
elif page == "Make Prediction":

    st.title("Predict Customer Churn")
    # Allow the user to select a customer by ID
    customer_id = st.selectbox(
        "Select Customer ID",
        df["customer_id"].tolist()
    )
    # Retrieve information about the selected customer
    customer = df[
        df["customer_id"] == customer_id
    ].copy()

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Tenure",
        f"{customer['tenure'].iloc[0]} months"
    )

    col2.metric(
        "Monthly Charges",
        f"${customer['monthly_charges'].iloc[0]:.2f}"
    )

    col3.metric(
        "Contract",
        customer["contract"].iloc[0]
    )

    st.dataframe(
        customer.drop(columns=["churn"]).T,
        use_container_width=True
    )
    # Execute prediction when the user clicks the button
    if st.button(
        "Predict Customer Churn",
        type="primary"
    ):

        features = customer.drop(
            columns=["customer_id", "churn"]
        )

        prediction = int(
            model.predict(features)[0]
        )

        probability = float(
            model.predict_proba(features)[0][1]
        )

        st.subheader("Prediction Result")

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        st.progress(probability)

        if prediction == 1:
            st.warning(
                "High Risk: Customer may leave."
            )
        else:
            st.success(
                "Low Risk: Customer may stay."
            )

        
        with engine.begin() as conn:

            conn.execute(
                text("""
                    INSERT INTO predictions (
                        customer_id,
                        predicted_churn,
                        probability,
                        model_name
                    )
                    VALUES (
                        :customer_id,
                        :prediction,
                        :probability,
                        :model_name
                    )
                """),
                {
                    "customer_id": customer_id,
                    "prediction": prediction,
                    "probability": probability,
                    "model_name": "Random Forest - Live"
                }
            )

        st.success(
            "Prediction saved to PostgreSQL!"
        )

# PAGE 4:PREDICTION HISTORY
elif page == "Prediction History":

    st.title("Prediction History")
    st.caption("Results stored in PostgreSQL")
     # Retrieve prediction history from newest to oldest
    predictions = pd.read_sql(
        """
        SELECT
            prediction_id,
            customer_id,
            predicted_churn, 
            probability,
            model_name,
            created_at
    
        FROM predictions
        ORDER BY prediction_id DESC
        """,
        engine
    )

    st.metric(
        "Total Saved Predictions",
        len(predictions)
    )

    prediction_type = st.selectbox(
        "Filter Predictions",
        ["All", "Test Predictions", "Live Predictions"]
    )

    if prediction_type == "Live Predictions":
        predictions = predictions[
            predictions["model_name"]
            == "Random Forest - Live"
        ]

    elif prediction_type == "Test Predictions":
        predictions = predictions[
            predictions["model_name"]
            == "Random Forest"
        ]

    st.dataframe(
        predictions,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Predictions CSV",
        predictions.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv"
    )

st.sidebar.divider()
st.sidebar.caption(
    "Customer Churn Prediction Project"
)
