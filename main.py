import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.data_loader import load_data, explore_data
from src.preprocessing import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model
from sklearn.model_selection import train_test_split

def main():
    print("=" * 60)
    print("Projeto de Redes Neurais Artificiais")
    print("Dataset: Breast Cancer Wisconsin")
    print("=" * 60)
    
    print("\n[1/4] Carregando dados...")
    df = load_data()
    
    print("\n[2/4] Explorando dados...")
    explore_data(df)
    
    print("\n[3/4] Pré-processando dados...")
    X_train, X_test, y_train, y_test, scaler, label_encoder = preprocess_data(df)
    print(f"Formato do conjunto de treino: {X_train.shape}")
    print(f"Formato do conjunto de teste: {X_test.shape}")
    
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    print(f"Formato do conjunto de validação: {X_val.shape}")
    
    print("\n[4/4] Treinando rede neural...")
    model, history = train_model(
        X_train_split, y_train_split, 
        X_val, y_val,
        epochs=100,
        batch_size=32
    )
    
    print("\n" + "=" * 60)
    print("Avaliando modelo no conjunto de teste...")
    print("=" * 60)
    results = evaluate_model(model, X_test, y_test, history)
    
    print(f"\n{'='*60}")
    print(f"Acurácia Final no Teste: {results['accuracy']:.4f}")
    print(f"{'='*60}")
    
    model.save('results/model.h5')
    print("\nModelo salvo em: results/model.h5")

if __name__ == "__main__":
    main()

