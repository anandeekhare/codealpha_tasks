# Customer Churn Prediction

A binary-classification demonstration that estimates whether a customer may leave a service using tenure, monthly charges, and support calls.

## Run
```bash
pip install -r requirements.txt
python train.py
```

The included `data/customers.csv` is **synthetic demonstration data** created for this project. It is not a real customer dataset and model metrics should not be interpreted as business performance.

## Workflow
1. Load data with pandas.
2. Split training and test data.
3. Train a Logistic Regression classifier with feature scaling.
4. Evaluate using accuracy, precision, recall, F1-score and confusion matrix.
5. Predict churn for a sample customer.

## Files
- `data/customers.csv` — synthetic example dataset
- `train.py` — preprocessing, model training and evaluation
- `requirements.txt` — dependencies
