# Importing required libraries
import numpy as np
import pandas as pd
import yaml  # Import global simple – pas de CLoader pour éviter l'erreur
import os
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# Function to read the csv file (améliorée pour délimiteurs et encodage)
def read_data_csv(file_path, **kwargs):
    # Test différents délimiteurs pour fixer le problème "tout en colonne A"
    delimiters = [',', ';', '\t', ' ']  # Virgule, point-virgule, tab, espace
    for delim in delimiters:
        try:
            raw_data_csv = pd.read_csv(file_path, sep=delim, encoding='utf-8', nrows=5)  # Test 5 lignes d'abord
            if raw_data_csv.shape[1] == 15:  # Si 15 colonnes (comme le projet), c'est bon !
                print(f"✓ Délimiteur détecté : '{delim}'. Dataset chargé : {raw_data_csv.shape[0]} lignes, {raw_data_csv.shape[1]} colonnes")
                # Recharge complet
                raw_data_csv = pd.read_csv(file_path, sep=delim, encoding='utf-8')
                print(raw_data_csv.head())
                return raw_data_csv
        except Exception as e:
            print(f"Échec avec délimiteur '{delim}' : {e}")
            continue
    # Si rien ne marche, essai par défaut
    raise ValueError("Impossible de charger le CSV : essayez de vérifier le délimiteur manuellement.")

# Function to find contamination score (version originale avec 'Class')
def find_contamination(target_var, data):
    Fraud = data[data[target_var]==1]
    Valid = data[data[target_var]==0]
    contamination = len(Fraud)/float(len(Valid))
    print("Contamination: ", contamination)
    print("Fraud Class : {}".format(len(Fraud)))
    print("Normal Class : {}".format(len(Valid)))
    return contamination

# Function for reading config file (avec encodage UTF-8 forcé pour fixer UnicodeDecodeError)
def read_config(path):
    with open(path, 'r', encoding='utf-8') as stream:  # ← Ceci fixe l'erreur charmap/0x90
        config = yaml.safe_load(stream)
    return config

# Bonus : Fonctions pour plots (EDA, comme dans la méthodologie)
def plot_correlation_heatmap(df, output_path='output/correlation_heatmap.png'):
    """Trace la heatmap de corrélation des features."""
    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', center=0)
    plt.title('Heatmap de Corrélation des Features')
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Heatmap sauvée dans {output_path}")

def plot_outlier_counts(y_true, y_pred_if, y_pred_lof, output_path='output/outlier_counts.png'):
    """Trace le comptage des anomalies prédites pour IF et LOF."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Distribution vraie
    axes[0].bar(['Normal', 'Fraude'], [len(y_true[y_true==0]), len(y_true[y_true==1])])
    axes[0].set_title('Distribution Vraie')
    
    # Prédictions IF
    axes[1].bar(['Normal', 'Fraude (IF)'], [sum(y_pred_if==0), sum(y_pred_if==1)])
    axes[1].set_title('Prédictions IF')
    
    # Prédictions LOF
    axes[2].bar(['Normal', 'Fraude (LOF)'], [sum(y_pred_lof==0), sum(y_pred_lof==1)])
    axes[2].set_title('Prédictions LOF')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Graphique des comptages sauvé dans {output_path}")