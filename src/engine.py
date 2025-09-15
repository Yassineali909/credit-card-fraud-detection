# Updated src/engine.py (minor addition: summary email after batch processing)
# Integrates with the same send_fraud_notification but for summary.
# Note: For batch, sends a single summary email with count and top frauds.

import sys
import os
import time  # Pour timing
from datetime import datetime  # Pour logs avec timestamp

# Fix pour imports : Ajoute la racine du projet au path Python
project_root = os.getcwd()  # Racine du projet (où vous lancez le script)
sys.path.insert(0, project_root)

# Importing required packages
import numpy as np
import pandas as pd
import pickle
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from ml_pipeline.utils import read_config, read_data_csv, find_contamination, plot_correlation_heatmap, plot_outlier_counts
from ml_pipeline.preprocessing import handle_null_values
from ml_pipeline.model import train_IF, train_lof, predict_scores, anomaly_scores, save_model
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def log_step(message):
    """Log avec timestamp pour suivi."""
    print(f"{datetime.now().strftime('%H:%M:%S')} - {message}")

def send_summary_notification(num_frauds_if, num_frauds_lof, top_frauds_if, top_frauds_lof, config):
    """
    Send summary email after batch processing.
    """
    EMAIL_CONFIG = config.get('EMAIL', {})
    SENDER_EMAIL = EMAIL_CONFIG.get('sender_email', 'your_gmail@gmail.com')
    SENDER_PASSWORD = EMAIL_CONFIG.get('sender_password', '')
    RECIPIENT_EMAIL = EMAIL_CONFIG.get('recipient_email', 'yassineali578@gmail.com')
    
    if not SENDER_PASSWORD:
        log_step("Pas de config email, notification ignorée.")
        return
    
    msg = MIMEMultipart()
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECIPIENT_EMAIL
    msg['Subject'] = f"RAPPORT FRAUDE: {num_frauds_if + num_frauds_lof} Transactions Suspectes Détectées"
    
    body = f"""
    Rapport de détection de fraudes sur le batch de transactions.
    
    Résumé:
    - Fraudes détectées par IF: {num_frauds_if}
    - Fraudes détectées par LOF: {num_frauds_lof}
    
    Top 5 fraudes IF (par score bas):
    {top_frauds_if.to_string(index=False)}
    
    Top 5 fraudes LOF (par score bas):
    {top_frauds_lof.to_string(index=False)}
    
    Vérifiez output/transaction_data_with_scores.csv pour détails complets.
    """
    msg.attach(MIMEText(body, 'plain'))
    
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        text = msg.as_string()
        server.sendmail(SENDER_EMAIL, RECIPIENT_EMAIL, text)
        server.quit()
        log_step("Notification email de résumé envoyée.")
    except Exception as e:
        log_step(f"Erreur envoi email résumé: {e}")

def main():
    start_time = time.time()
    log_step("Démarrage du pipeline.")

    try:
        # Lecture config
        config = read_config("C:\\Users\\yassi\\Downloads\\Modular_code(36)\\Modular_code\\input\\config.yaml")
        log_step("Config chargée avec succès.")

        # Création output_path si manquant
        output_path = config['DATA']['output_path']
        os.makedirs(output_path, exist_ok=True)
        log_step(f"Dossier output créé : {output_path}")

        # Lecture des données
        data_start = time.time()
        transaction_data = read_data_csv(config['DATA']['data_path'])
        log_step(f"Données chargées en {time.time() - data_start:.2f}s.")

        # Gestion des valeurs manquantes
        prep_start = time.time()
        transaction_data = handle_null_values(transaction_data)
        log_step(f"Préprocessing terminé en {time.time() - prep_start:.2f}s.")

        # Calcul contamination (utilise 'Class')
        contam_start = time.time()
        contamination_score = find_contamination('Class', transaction_data)
        # Utilise contamination de config si disponible, sinon estimée
        if 'contamination_if' in config['MODEL']:
            config_contam = float(config['MODEL']['contamination_if'])
            log_step(f"Utilisation contamination de config : {config_contam:.4f}")
            contamination_score = config_contam
        log_step(f"Contamination calculée en {time.time() - contam_start:.2f}s : {contamination_score:.4f}")

        # Séparation X (features) et y (labels)
        X = transaction_data.drop('Class', axis=1)
        y = transaction_data['Class']
        log_step(f"Features (X): {X.shape}, Labels (y): {y.shape}")

        # Scaling
        scale_start = time.time()
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        log_step(f"Données scalées en {time.time() - scale_start:.2f}s.")

        # Plot corrélation (EDA)
        plot_correlation_heatmap(X_scaled, os.path.join(output_path, 'correlation_heatmap.png'))
        log_step("Heatmap de corrélation générée.")

        # Entraînement Isolation Forest
        if_start = time.time()
        n_estimators = int(config['MODEL'].get('n_estimators_if', 100))
        clf = train_IF(X_scaled, contamination=contamination_score, n_estimators=n_estimators)
        log_step(f"Isolation Forest entraîné en {time.time() - if_start:.2f}s.")

        # Prédiction scores IF
        if_scores = predict_scores(clf, X_scaled)
        transaction_data['IF_scores'] = if_scores

        # Prédictions IF
        if_pred = clf.predict(X_scaled)
        if_pred_mapped = np.where(if_pred == -1, 1, 0)

        # Sauvegarde IF + scaler
        save_model(clf, "IF", output_path)
        with open(os.path.join(output_path, 'scaler.pkl'), 'wb') as f:
            pickle.dump(scaler, f)
        log_step("Modèle IF et scaler sauvegardés.")

        # Entraînement LOF
        lof_start = time.time()
        n_neighbors = int(config['MODEL'].get('n_neighbors_lof', 20))
        lof = train_lof(X_scaled, contamination=contamination_score, n_neighbors=n_neighbors)
        log_step(f"LOF entraîné en {time.time() - lof_start:.2f}s.")

        # Scores anomalie LOF
        lof_scores = anomaly_scores(lof, X_scaled)
        transaction_data['LOF_scores'] = lof_scores

        # Prédictions LOF
        lof_pred = lof.fit_predict(X_scaled)
        lof_pred_mapped = np.where(lof_pred == -1, 1, 0)

        # Sauvegarde LOF
        save_model(lof, "LOF", output_path)
        log_step("Modèle LOF sauvegardé.")

        # Plot outlier counts
        plot_outlier_counts(y, pd.Series(if_pred_mapped), pd.Series(lof_pred_mapped), 
                          os.path.join(output_path, 'outlier_counts.png'))
        log_step("Graphique des comptages généré.")

        # Évaluation
        log_step("Début de l'évaluation.")
        print("\n=== ÉVALUATION ===")
        print("Isolation Forest:")
        print(classification_report(y, if_pred_mapped))
        print(f"ROC AUC IF: {roc_auc_score(y, if_scores):.4f}")

        print("\nLocal Outlier Factor:")
        print(classification_report(y, lof_pred_mapped))
        print(f"ROC AUC LOF: {roc_auc_score(y, lof_scores):.4f}")

        # Nombre d'anomalies détectées
        nb_fraudes_if = sum(if_pred_mapped == 1)
        nb_fraudes_lof = sum(lof_pred_mapped == 1)
        log_step(f"Anomalies détectées - IF: {nb_fraudes_if}, LOF: {nb_fraudes_lof}")

        # Top 5 fraudes pour notification (sorted by scores ascending = most anomalous)
        top_frauds_if = transaction_data[if_pred_mapped == 1].nsmallest(5, 'IF_scores')[['Timestamp', 'Value', 'IF_scores']]
        top_frauds_lof = transaction_data[lof_pred_mapped == 1].nsmallest(5, 'LOF_scores')[['Timestamp', 'Value', 'LOF_scores']]

        # Send summary notification
        send_summary_notification(nb_fraudes_if, nb_fraudes_lof, top_frauds_if, top_frauds_lof, config)

        # Confusion Matrix plot (pour IF et LOF)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        sns.heatmap(confusion_matrix(y, if_pred_mapped), annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Confusion Matrix - Isolation Forest')
        axes[0].set_ylabel('Vrai Label')
        axes[0].set_xlabel('Prédiction')
        sns.heatmap(confusion_matrix(y, lof_pred_mapped), annot=True, fmt='d', cmap='Blues', ax=axes[1])
        axes[1].set_title('Confusion Matrix - LOF')
        axes[1].set_ylabel('Vrai Label')
        axes[1].set_xlabel('Prédiction')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'confusion_matrices.png'))
        plt.close()
        log_step("Matrices de confusion générées.")

        # Plot ROC curves
        fpr_if, tpr_if, _ = roc_curve(y, if_scores)
        fpr_lof, tpr_lof, _ = roc_curve(y, lof_scores)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr_if, tpr_if, label='Isolation Forest (AUC = {:.4f})'.format(roc_auc_score(y, if_scores)))
        plt.plot(fpr_lof, tpr_lof, label='LOF (AUC = {:.4f})'.format(roc_auc_score(y, lof_scores)))
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend()
        plt.savefig(os.path.join(output_path, 'roc_curves.png'))
        plt.close()
        log_step("Courbes ROC générées.")

        # Sauvegarde DF avec scores
        transaction_data.to_csv(os.path.join(output_path, 'transaction_data_with_scores.csv'), index=False)
        log_step("DF avec scores sauvegardé.")

        end_time = time.time()
        log_step(f"Pipeline terminé en {end_time - start_time:.2f} secondes ! Vérifiez output/ pour modèles, plots et CSV.")

    except FileNotFoundError as e:
        log_step(f"Erreur : Fichier non trouvé - {e}")
    except Exception as e:
        log_step(f"Erreur inattendue dans le pipeline : {e}")
        raise

if __name__ == "__main__":
    main()