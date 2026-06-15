# Earthquake Risk Classifier

A real-time earthquake risk classification system that pulls live seismic data from USGS and predicts the alert level using a trained Random Forest model.

---

## What It Does

Most earthquake datasets just end at model training. This project goes further — it connects to the USGS live feed, fetches real earthquakes happening around the world, and classifies each one as Green, Yellow, Orange, or Red risk using a machine learning model trained on 1,300 balanced seismic records.

There's also a manual prediction mode where you can enter earthquake parameters yourself and get an instant risk classification.

---

## Features

- Live earthquake data from the USGS API (no API key needed)
- Risk classification using Random Forest — 92.86% test accuracy
- Interactive world map with magnitude-scaled, color-coded markers
- Event log table with location, depth, magnitude, and predicted alert level
- Manual prediction tab for custom earthquake parameters
- Sidebar filters for date range and minimum magnitude

---

## Tech Stack

- Python, Scikit-learn, Random Forest
- Streamlit, PyDeck
- USGS Earthquake Hazards API
- Pandas, NumPy, Joblib

---

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/salmasalu/earthquake-risk-classifier
cd earthquake-risk-classifier
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the app**
```bash
streamlit run app.py
```

---

## Model Details

Trained on a balanced dataset of 1,300 USGS earthquake records with 4 alert classes (Green / Yellow / Orange / Red), each with 325 samples.

**Features used:**
- Magnitude, Depth, CDI, MMI, Significance Score
- 5 engineered features: seismic energy proxy, shallow quake flag, magnitude × MMI, depth log, magnitude/depth ratio

**Results:**

| Model | Test Accuracy |
|---|---|
| Random Forest | 92.86% |
| XGBoost | 92.86% |
| Gradient Boosting | 91.67% |
| SVM | 82.94% |
| Logistic Regression | 66.67% |

Random Forest was selected as the final model.

---

## Project Structure

```
earthquake-risk-classifier/
├── app.py                          # Streamlit dashboard
├── predictor.py                    # Model loading and prediction
├── usgs_fetcher.py                 # USGS API integration
├── Earthquake_risk_prediction.py   # Model training script
├── earthquake_model.pkl            # Saved Random Forest model
├── earthquake_scaler.pkl           # Saved scaler
├── earthquake_label_encoder.pkl    # Saved label encoder
├── earthquake_alert_balanced_...   # Training dataset
└── requirements.txt
```

---

## Author

**Ummusalma P T**
AI/ML Engineer | Kerala, India
- LinkedIn: [linkedin.com/in/ummusalma-p-t](https://linkedin.com/in/ummusalma-p-t)
- Email: salmasalu667@gmail.com