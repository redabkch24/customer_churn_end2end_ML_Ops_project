import gradio as gr

from src.serving.ui.callbacks import predict_from_form


CUSTOM_CSS = """
.gradio-container {
    max-width: 1050px !important;
    margin: 0 auto !important;
}

#page-header {
    text-align: center;
    padding: 28px 12px 18px;
}

#page-header h1 {
    margin-bottom: 6px;
}

#result-box {
    min-height: 250px;
}

.result-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 28px;
    margin: 8px 0;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
}

.result-eyebrow {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.2px;
}

.result-status {
    font-size: 28px;
    font-weight: 750;
    margin: 12px 0 6px;
}

.result-description {
    color: #475569;
    margin-bottom: 26px;
}

.probability-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #111827;
    margin-bottom: 10px;
}

.probability-row span {
    color: #111827;
    font-size: 10px;
}

.probability-row strong {
    color: #111827;
    font-size: 22px;
}

.probability-track {
    height: 12px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
}

.probability-fill {
    height: 100%;
    border-radius: 999px;
}

.result-footer {
    color: #64748b;
    font-size: 13px;
    margin-top: 16px;
}
"""


with gr.Blocks(
    title="Customer Churn Predictor",
    css=CUSTOM_CSS,
) as demo:
    gr.Markdown(
        """
        # Customer Churn Predictor
        Enter the customer details to estimate their likelihood of churn.
        """,
        elem_id="page-header",
    )

    with gr.Group():
        gr.Markdown("### Customer details")

        with gr.Row():
            gender = gr.Dropdown(
                ["Female", "Male"],
                label="Gender",
                value="Female",
            )
            senior_citizen = gr.Radio(
                [0, 1],
                label="Senior citizen",
                value=0,
            )
            partner = gr.Dropdown(
                ["Yes", "No"],
                label="Partner",
                value="No",
            )
            dependents = gr.Dropdown(
                ["Yes", "No"],
                label="Dependents",
                value="No",
            )

    with gr.Group():
        gr.Markdown("### Services")

        with gr.Row():
            phone_service = gr.Dropdown(
                ["Yes", "No"],
                label="Phone service",
                value="Yes",
            )
            multiple_lines = gr.Dropdown(
                ["Yes", "No", "No phone service"],
                label="Multiple lines",
                value="No",
            )
            internet_service = gr.Dropdown(
                ["DSL", "Fiber optic", "No"],
                label="Internet service",
                value="Fiber optic",
            )

        with gr.Row():
            online_security = gr.Dropdown(
                ["Yes", "No", "No internet service"],
                label="Online security",
                value="No",
            )
            online_backup = gr.Dropdown(
                ["Yes", "No", "No internet service"],
                label="Online backup",
                value="Yes",
            )
            device_protection = gr.Dropdown(
                ["Yes", "No", "No internet service"],
                label="Device protection",
                value="No",
            )

        with gr.Row():
            tech_support = gr.Dropdown(
                ["Yes", "No", "No internet service"],
                label="Tech support",
                value="No",
            )
            streaming_tv = gr.Dropdown(
                ["Yes", "No", "No internet service"],
                label="Streaming TV",
                value="Yes",
            )
            streaming_movies = gr.Dropdown(
                ["Yes", "No", "No internet service"],
                label="Streaming movies",
                value="Yes",
            )

    with gr.Group():
        gr.Markdown("### Contract and billing")

        with gr.Row():
            contract = gr.Dropdown(
                ["Month-to-month", "One year", "Two year"],
                label="Contract",
                value="Month-to-month",
            )
            paperless_billing = gr.Dropdown(
                ["Yes", "No"],
                label="Paperless billing",
                value="Yes",
            )
            payment_method = gr.Dropdown(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                label="Payment method",
                value="Electronic check",
            )

        with gr.Row():
            tenure = gr.Number(
                label="Tenure (months)",
                value=1,
                precision=0,
            )
            monthly_charges = gr.Number(
                label="Monthly charges",
                value=85.0,
            )
            total_charges = gr.Number(
                label="Total charges",
                value=85.0,
            )

    predict_button = gr.Button("Predict churn", variant="primary")

    output = gr.HTML(
        value="""
        <div class="result-card">
          <div class="result-eyebrow">PREDICTION RESULT</div>
          <div class="result-description">
            Complete the form, then select <strong>Predict churn</strong>.
          </div>
        </div>
        """,
        elem_id="result-box",
    )

    predict_button.click(
        fn=predict_from_form,
        inputs=[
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
        ],
        outputs=output,
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)