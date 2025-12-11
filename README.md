# Projeto de Redes Neurais Artificiais

## Objetivo

Prever se um tumor de câncer de mama é benigno ou maligno usando redes neurais artificiais com múltiplas camadas ocultas.

## Dataset

Dataset: Breast Cancer Wisconsin (wisc_bc_data.csv)
Fonte: https://github.com/stedy/Machine-Learning-with-R-datasets

## Arquitetura da Rede Neural

- Camada de entrada: 30 características
- Camada oculta 1: 128 neurônios (ReLU) + Dropout 0.3
- Camada oculta 2: 64 neurônios (ReLU) + Dropout 0.3
- Camada oculta 3: 32 neurônios (ReLU) + Dropout 0.2
- Camada de saída: 2 neurônios (Softmax)

## Como executar

1. Instalar dependências:
```bash
pip install -r requirements.txt
```

2. Executar o projeto:
```bash
python main.py
```

## Resultados

Os resultados são salvos na pasta `results/` com:
- Métricas de avaliação
- Gráficos de histórico de treinamento
- Matriz de confusão
- Modelo treinado (model.h5)

