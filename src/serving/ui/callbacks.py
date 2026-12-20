from src.serving.predict import predict
import requests

import src.churn_project.config as config


API_URL = "http://localhost:8000/predict"


def predict_from_form(
    gender,
    senior_citizen,
    partner,
    dependents,
    tenure,
    phone_service,
    multiple_lines,
    internet_service,
    online_security,
    online_backup,
    device_protection,
    tech_support,
    streaming_tv,
    streaming_movies,
    contract,
    paperless_billing,
    payment_method,
    monthly_charges,
    total_charges,
):
    """Convert form values to a customer record and return a prediction card."""
    customer = {
        "gender": gender,
        "SeniorCitizen": int(senior_citizen),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    response = requests.post(
        API_URL,
        json={"customer": customer, "threshold": config.DEFAULT_THRESHOLD},
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()
    probability = result["churn_probability"] * 100
    is_churn = result["prediction"] == 1
    color = "#dc2626" if is_churn else "#059669"
    status = result["label"]
    explanation = (
        "This customer is above the selected churn threshold."
        if is_churn
        else "This customer is below the selected churn threshold."
    )

    return f"""
    <div class="result-card" style="border-top: 6px solid {color};">
      <div class="result-eyebrow">PREDICTION RESULT</div>
      <div class="result-status" style="color: {color};">{status}</div>
      <div class="result-description">{explanation}</div>
      <div class="probability-row">
        <span>Churn probability</span>
        <strong>{probability:.1f}%</strong>
      </div>
      <div class="probability-track">
        <div class="probability-fill"
             style="width: {probability:.1f}%; background: {color};">
        </div>
      </div>
      <div class="result-footer">
        Decision threshold: {result["threshold"]:.0%}
      </div>
    </div>
    """
