from src.ml_pipeline.utils import read_data_csv  # Importe la fonction fixée

try:
    df = read_data_csv('input/credit_card_transactional_data.csv')
    print("✅ Chargé ! Shape:", df.shape)  # Devrait être (140000, 15)
    print(df.columns.tolist())  # Devrait lister ['V1', 'V2', ..., 'V15']
    print(df.dtypes)  # Toutes float64
except Exception as e:
    print("❌ Erreur:", e)