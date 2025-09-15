# Updated demo_api.py (FastAPI demo with email notification for fraud)
# Add to requirements.txt: (already has fastapi, uvicorn)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import yaml
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

app = FastAPI(title="Credit Card Fraud Detection API", version="1.0")

# Load config
with open('input/config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

MODEL_PATH_IF = 'output/IF_model.pkl'
SCALER_PATH = 'output/scaler.pkl'

# Email config
EMAIL_CONFIG = config.get('EMAIL', {})
SENDER_EMAIL = EMAIL_CONFIG.get('sender_email', 'your_gmail@gmail.com')  # Set in config
SENDER_PASSWORD = EMAIL_CONFIG.get('sender_password', '')  # App password
RECIPIENT_EMAIL = EMAIL_CONFIG.get('recipient_email', 'yassineali578@gmail.com')

class TransactionRequest(BaseModel):
    Timestamp: float
    Value: float
    C1: float
    C2: float
    C3: float
    C4: float
    C5: float
    C6: float
    C7: float
    C8: float
    C9: float
    C10: float
    C11: float
    C12: float

def send_fraud_notification(transaction_data, anomaly_score, is_fraud):
    """
    Send email notification if fraud is detected.
    """
    if not is_fraud:
        return
    
    msg = MIMEMultipart()
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECIPIENT_EMAIL
    msg['Subject'] = "ALERTE FRAUDE: Transaction Suspecte Détectée"
    
    body = f"""
    Une transaction frauduleuse potentielle a été détectée !
    
    Détails de la transaction:
    - Timestamp: {transaction_data['Timestamp']}
    - Value: {transaction_data['Value']}
    - Score d'anomalie: {anomaly_score:.4f} (plus bas = plus suspect)
    
    Veuillez vérifier immédiatement.
    """
    msg.attach(MIMEText(body, 'plain'))
    
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        text = msg.as_string()
        server.sendmail(SENDER_EMAIL, RECIPIENT_EMAIL, text)
        server.quit()
        print(f"Notification email envoyée à {RECIPIENT_EMAIL}")
    except Exception as e:
        print(f"Erreur envoi email: {e}")

@app.on_event("startup")
async def load_models():
    global if_model, scaler
    try:
        with open(MODEL_PATH_IF, 'rb') as f:
            if_model = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="Models not found. Run training first.")

@app.post("/predict")
async def predict_fraud(request: TransactionRequest):
    """
    Predict if a transaction is fraudulent using IF model.
    If fraud, send email notification.
    """
    features = np.array([[request.Timestamp, request.Value, request.C1, request.C2, request.C3,
                          request.C4, request.C5, request.C6, request.C7, request.C8,
                          request.C9, request.C10, request.C11, request.C12]])
    
    features_scaled = scaler.transform(features)
    score = if_model.decision_function(features_scaled)[0]
    prediction = if_model.predict(features_scaled)[0]
    is_fraud = 1 if prediction == -1 else 0
    
    # Prepare transaction data for notification
    transaction_data = {
        'Timestamp': request.Timestamp,
        'Value': request.Value,
        # Add other fields if needed
    }
    
    # Send notification if fraud
    send_fraud_notification(transaction_data, score, is_fraud)
    
    return {
        "anomaly_score": float(score),
        "is_fraud": bool(is_fraud),
        "threshold": if_model.contamination
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)