
import os
import numpy as np
import pandas as pd
import gradio as gr
import joblib

from tensorflow import keras


# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "my_model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")


# ==========================================
# 2. LOAD TRAINED MODEL AND SCALER
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"my_model.keras not found at {MODEL_PATH}. "
        "Run the notebook or train script first."
    )

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        f"scaler.pkl not found at {SCALER_PATH}. "
        "Run the notebook or train script first."
    )

model = keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("Model loaded successfully!")
print("Scaler loaded successfully!")


# ==========================================
# 3. FEATURE NAMES
# ==========================================

FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]


# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================

def predict_default(
    LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
    PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
    BILL_AMT1, BILL_AMT2, BILL_AMT3,
    BILL_AMT4, BILL_AMT5, BILL_AMT6,
    PAY_AMT1, PAY_AMT2, PAY_AMT3,
    PAY_AMT4, PAY_AMT5, PAY_AMT6
):

    values = [
        LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
        PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
        BILL_AMT1, BILL_AMT2, BILL_AMT3,
        BILL_AMT4, BILL_AMT5, BILL_AMT6,
        PAY_AMT1, PAY_AMT2, PAY_AMT3,
        PAY_AMT4, PAY_AMT5, PAY_AMT6
    ]

    if any(v is None for v in values):
        raise gr.Error("Please enter all customer details.")

    # Convert input into DataFrame
    input_data = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    # Apply saved scaler
    input_scaled = scaler.transform(input_data)

    # Predict probability
    y_prob = model.predict(
        input_scaled,
        verbose=0
    )[0][0]

    # Classification threshold
    y_pred = (y_prob >= 0.5).astype(int)

    if y_pred == 1:
        prediction = "Customer is likely to default."
    else:
        prediction = "Customer is unlikely to default."

    probability = f"{y_prob * 100:.2f}%"

    return prediction, probability


# ==========================================
# 5. GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Credit Card Default Prediction"
) as demo:

    gr.Markdown(
        """
        # Credit Card Default Prediction

        Predict whether a customer is likely to default
        on their next credit card payment.
        """
    )

    with gr.Row():

        with gr.Column():

            gr.Markdown("### Customer Information")

            limit_bal = gr.Number(
                label="Credit Limit",
                value=50000
            )

            sex = gr.Number(
                label="Sex (1 = Male, 2 = Female)",
                value=1
            )

            education = gr.Number(
                label="Education",
                value=2
            )

            marriage = gr.Number(
                label="Marriage",
                value=1
            )

            age = gr.Number(
                label="Age",
                value=30
            )

            gr.Markdown("### Repayment Status")

            pay_0 = gr.Number(label="PAY_0", value=0)
            pay_2 = gr.Number(label="PAY_2", value=0)
            pay_3 = gr.Number(label="PAY_3", value=0)
            pay_4 = gr.Number(label="PAY_4", value=0)
            pay_5 = gr.Number(label="PAY_5", value=0)
            pay_6 = gr.Number(label="PAY_6", value=0)

        with gr.Column():

            gr.Markdown("### Bill Amounts")

            bill_1 = gr.Number(label="BILL_AMT1", value=10000)
            bill_2 = gr.Number(label="BILL_AMT2", value=10000)
            bill_3 = gr.Number(label="BILL_AMT3", value=10000)
            bill_4 = gr.Number(label="BILL_AMT4", value=10000)
            bill_5 = gr.Number(label="BILL_AMT5", value=10000)
            bill_6 = gr.Number(label="BILL_AMT6", value=10000)

            gr.Markdown("### Previous Payment Amounts")

            amt_1 = gr.Number(label="PAY_AMT1", value=2000)
            amt_2 = gr.Number(label="PAY_AMT2", value=2000)
            amt_3 = gr.Number(label="PAY_AMT3", value=2000)
            amt_4 = gr.Number(label="PAY_AMT4", value=2000)
            amt_5 = gr.Number(label="PAY_AMT5", value=2000)
            amt_6 = gr.Number(label="PAY_AMT6", value=2000)

    predict_button = gr.Button(
        "Predict Default",
        variant="primary"
    )

    prediction_output = gr.Textbox(
        label="Prediction",
        interactive=False
    )

    probability_output = gr.Textbox(
        label="Default Probability",
        interactive=False
    )

    predict_button.click(
        fn=predict_default,

        inputs=[
            limit_bal, sex, education, marriage, age,
            pay_0, pay_2, pay_3, pay_4, pay_5, pay_6,
            bill_1, bill_2, bill_3,
            bill_4, bill_5, bill_6,
            amt_1, amt_2, amt_3,
            amt_4, amt_5, amt_6
        ],

        outputs=[
            prediction_output,
            probability_output
        ]
    )


# ==========================================
# 6. LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":
    demo.launch()
