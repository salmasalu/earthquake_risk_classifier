import numpy as np
import joblib
import pandas as pd

MODEL_PATH   = "earthquake_model.pkl"
SCALER_PATH  = "earthquake_scaler.pkl"
ENCODER_PATH = "earthquake_label_encoder.pkl"

model         = joblib.load(MODEL_PATH)
scaler        = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply same feature engineering as training script."""
    df = df.copy()
    df['mag_x_mmi']       = df['magnitude'] * df['mmi']
    df['shallow_quake']   = (df['depth'] < 70).astype(int)
    df['depth_log']       = np.log1p(df['depth'])
    df['mag_depth_ratio'] = df['magnitude'] / (df['depth'] + 1)
    df['energy_proxy']    = 10 ** (1.5 * df['magnitude'])
    return df


FEATURE_COLS = [
    'magnitude', 'depth', 'cdi', 'mmi', 'sig',
    'mag_x_mmi', 'shallow_quake', 'depth_log',
    'mag_depth_ratio', 'energy_proxy'
]


def predict_alert(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a DataFrame with columns: magnitude, depth, cdi, mmi, sig
    Returns the same DataFrame with added 'predicted_alert' and 'confidence' columns.
    """
    df = engineer_features(df)
    X = df[FEATURE_COLS]

    predictions  = model.predict(X)
    probabilities = model.predict_proba(X)

    df['predicted_alert'] = label_encoder.inverse_transform(predictions)
    df['confidence']      = (probabilities.max(axis=1) * 100).round(1)

    return df


def predict_single(magnitude: float, depth: float, cdi: float, mmi: float, sig: float) -> dict:
    """Predict alert level for a single earthquake."""
    row = pd.DataFrame([{
        'magnitude': magnitude,
        'depth':     depth,
        'cdi':       cdi,
        'mmi':       mmi,
        'sig':       sig
    }])
    result = predict_alert(row)
    return {
        'predicted_alert': result['predicted_alert'].iloc[0],
        'confidence':      result['confidence'].iloc[0]
    }