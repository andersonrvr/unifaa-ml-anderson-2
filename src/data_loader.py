import pandas as pd
import numpy as np

def load_data():
    url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/wisc_bc_data.csv"
    df = pd.read_csv(url)
    return df

def explore_data(df):
    print("Formato do Dataset:", df.shape)
    print("\nPrimeiras 5 linhas:")
    print(df.head())
    print("\nInformações dos Dados:")
    print(df.info())
    print("\nValores Faltantes:")
    print(df.isnull().sum().sum())
    print("\nDistribuição da Variável Alvo:")
    if 'diagnosis' in df.columns:
        print(df['diagnosis'].value_counts())
    print("\nResumo Estatístico:")
    print(df.describe())
    return df

