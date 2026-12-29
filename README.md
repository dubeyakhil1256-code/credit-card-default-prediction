# 💳 Credit Card Default Prediction Using Artificial Neural Networks

An end-to-end Machine Learning project that predicts the probability of credit card payment default using an Artificial Neural Network (ANN), built with TensorFlow/Keras and deployed through an interactive Gradio web application.

## 📌 Project Overview

Credit card default prediction is an important problem in the financial industry. Identifying customers who are likely to default can help financial institutions assess credit risk and make better-informed decisions.

In this project, I developed an Artificial Neural Network to classify whether a customer is likely to default on their next credit card payment based on their demographic information, credit limit, repayment history, bill amounts, and previous payment amounts.

The project covers data preprocessing, feature scaling, neural network development, model evaluation, and deployment.

## 🎯 Project Objectives

- Predict whether a customer will default on their next credit card payment.
- Explore customer financial and repayment behaviour.
- Build an Artificial Neural Network using TensorFlow/Keras.
- Evaluate model performance using classification metrics.
- Deploy the trained model through an interactive Gradio interface.

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation |
| Matplotlib & Seaborn | Data visualisation |
| Scikit-learn | Data preprocessing and evaluation |
| TensorFlow / Keras | Neural network development |
| Gradio | Interactive web application |
| Joblib | Saving and loading the scaler |
| Jupyter Notebook | Model development and experimentation |

## 📂 Project Structure

```text
credit-card-default-prediction/
│
├── Untitled12.ipynb       # Data analysis, model training and evaluation
├── app.py                 # Gradio web application
├── my_model.keras         # Trained ANN model
├── scaler.pkl             # Saved StandardScaler
├── requirements.txt       # Project dependencies
├── .gitignore             # Files excluded from Git
└── README.md              # Project documentation
```

**Note:** The original dataset is not included in this repository.

## 📊 Dataset Description

The project uses the Default of Credit Card Clients dataset.

The dataset contains customer information and historical credit card payment records.

The model uses 23 input features, grouped into:

- **Credit information:** Credit limit and customer demographics.
- **Repayment history:** Monthly repayment status.
- **Bill amounts:** Outstanding bill amounts over previous months.
- **Payment amounts:** Previous payment amounts.

**Target Variable:** `default payment next month`

- `0` – No default
- `1` – Default

## 🧠 Model Architecture

An Artificial Neural Network was developed using TensorFlow/Keras.

The architecture consists of:

| Layer | Configuration |
|---|---|
| Input Layer | 23 features |
| Dense Layer 1 | 128 neurons, ReLU |
| Batch Normalization | Applied |
| Dropout | 0.3 |
| Dense Layer 2 | 64 neurons, ReLU |
| Batch Normalization | Applied |
| Dropout | 0.2 |
| Dense Layer 3 | 32 neurons, ReLU |
| Output Layer | 1 neuron, Sigmoid |

**Model Compilation:**

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Evaluation Metric: Accuracy

**Preprocessing:**

StandardScaler was used to standardise the input features before training the neural network.

The fitted scaler was saved separately and reused during prediction to ensure consistent preprocessing.

## 📈 Model Performance

The model achieved the following results on the evaluation dataset:

| Metric | Score |
|---|---:|
| Accuracy | 82.13% |
| ROC-AUC | 0.7748 |
| Default Class Precision | 0.67 |
| Default Class Recall | 0.36 |
| Default Class F1-Score | 0.47 |

### Confusion Matrix

| | Predicted: No Default | Predicted: Default |
|---|---:|---:|
| Actual: No Default | 4452 | 235 |
| Actual: Default | 837 | 476 |

**Observation:** The model achieves good overall accuracy, but its recall for the default class is relatively low. This indicates that further improvement in identifying customers who actually default is possible.

## 🌐 Gradio Web Application

The trained ANN model is integrated into a Gradio application.

The application allows users to:

- Enter customer financial information.
- Provide repayment history and bill/payment details.
- Generate a default prediction.
- View the predicted probability of default.

The application loads the previously trained model (`my_model.keras`) and saved scaler (`scaler.pkl`). Model training is kept separate from the deployment application.

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/dubeyakhil1256-code/credit-card-default-prediction.git
```

### 2. Navigate to the project directory

```bash
cd credit-card-default-prediction
```

### 3. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate it:

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Gradio application

```bash
python app.py
```

Open the local URL displayed in your terminal to access the application.

**Note:** The trained model and scaler files must be present in the project directory before running the application.

## 🔮 Future Improvements

- Improve recall for the default class.
- Experiment with different classification thresholds.
- Perform hyperparameter tuning.
- Compare ANN performance with traditional machine learning algorithms.
- Improve model interpretability using feature importance and SHAP.
- Enhance the Gradio interface with better visualisations and user experience.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. The predictions should not be treated as professional financial advice or used as the sole basis for real-world credit approval decisions.

## 👨‍💻 Author

**Akhil Dubey**

GitHub: [@dubeyakhil1256-code](https://github.com/dubeyakhil1256-code)

---

⭐ If you find this project interesting, feel free to explore the repository!
