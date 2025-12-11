from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def evaluate_model(model, X_test, y_test, history, output_dir='results'):
    os.makedirs(output_dir, exist_ok=True)
    
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n{'='*60}")
    print("Avaliação do Modelo - Rede Neural Artificial")
    print(f"{'='*60}")
    print(f"Acurácia:  {accuracy:.4f}")
    print(f"Precisão:  {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"\nMatriz de Confusão:")
    print(confusion_matrix(y_test, y_pred))
    print(f"\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred))
    
    plot_training_history(history, output_dir)
    plot_confusion_matrix(y_test, y_pred, output_dir)
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    save_results(results, output_dir)
    
    return results

def plot_training_history(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(history.history['accuracy'], label='Treino')
    axes[0].plot(history.history['val_accuracy'], label='Validação')
    axes[0].set_title('Acurácia durante o Treinamento')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('Acurácia')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['loss'], label='Treino')
    axes[1].plot(history.history['val_loss'], label='Validação')
    axes[1].set_title('Perda durante o Treinamento')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('Perda')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_history.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(y_test, y_pred, output_dir):
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Benigno', 'Maligno'],
                yticklabels=['Benigno', 'Maligno'])
    plt.title('Matriz de Confusão - Rede Neural')
    plt.ylabel('Rótulo Verdadeiro')
    plt.xlabel('Rótulo Previsto')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

def save_results(results, output_dir='results'):
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/metrics.txt', 'w', encoding='utf-8') as f:
        f.write("Resultados da Avaliação - Rede Neural Artificial\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Acurácia:  {results['accuracy']:.4f}\n")
        f.write(f"Precisão:  {results['precision']:.4f}\n")
        f.write(f"Recall:    {results['recall']:.4f}\n")
        f.write(f"F1-Score:  {results['f1']:.4f}\n")

