"""
Componente de Gráficos - Visualizaciones con Matplotlib y Seaborn
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_missing_data(df: pd.DataFrame):
    """
    Visualiza datos faltantes en el dataset
    
    Args:
        df: DataFrame a analizar
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    
    if len(missing) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        missing.plot(kind='barh', ax=ax, color='coral')
        ax.set_xlabel('Cantidad de Valores Nulos')
        ax.set_title('Valores Faltantes por Variable')
        ax.grid(axis='x', alpha=0.3)
        
        st.pyplot(fig)
        plt.close()
    else:
        st.info("✅ No hay valores faltantes para visualizar")


def plot_distribution(df: pd.DataFrame, column: str, bins: int = 30):
    """
    Muestra la distribución de una variable numérica
    
    Args:
        df: DataFrame con los datos
        column: Nombre de la columna a visualizar
        bins: Número de bins para el histograma
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(df[column].dropna(), bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
    ax.axvline(df[column].mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {df[column].mean():.2f}')
    ax.axvline(df[column].median(), color='green', linestyle='--', linewidth=2, label=f'Mediana: {df[column].median():.2f}')
    
    ax.set_xlabel(column)
    ax.set_ylabel('Frecuencia')
    ax.set_title(f'Distribución de {column}')
    ax.legend()
    ax.grid(alpha=0.3)
    
    st.pyplot(fig)
    plt.close()


def plot_correlation_matrix(df: pd.DataFrame, method: str = 'pearson'):
    """
    Visualiza la matriz de correlación
    
    Args:
        df: DataFrame con variables numéricas
        method: Método de correlación ('pearson', 'spearman', 'kendall')
    """
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    
    if numeric_df.shape[1] < 2:
        st.warning("⚠️ Se necesitan al menos 2 variables numéricas para calcular correlaciones")
        return
    
    corr = numeric_df.corr(method=method)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    sns.heatmap(
        corr,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=1,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )
    
    ax.set_title(f'Matriz de Correlación ({method.capitalize()})', fontsize=14, pad=20)
    
    st.pyplot(fig)
    plt.close()


def plot_boxplot(df: pd.DataFrame, columns: list = None):
    """
    Muestra boxplots para detectar outliers
    
    Args:
        df: DataFrame con los datos
        columns: Lista de columnas a visualizar (None = todas las numéricas)
    """
    if columns is None:
        columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    if not columns:
        st.warning("⚠️ No hay columnas numéricas para visualizar")
        return
    
    n_cols = min(3, len(columns))
    n_rows = (len(columns) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, col in enumerate(columns):
        axes[idx].boxplot(df[col].dropna(), vert=True)
        axes[idx].set_title(f'{col}')
        axes[idx].set_ylabel('Valor')
        axes[idx].grid(alpha=0.3)
    
    # Ocultar ejes vacíos
    for idx in range(len(columns), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def plot_categorical_distribution(df: pd.DataFrame, column: str, top_n: int = 10):
    """
    Visualiza la distribución de una variable categórica
    
    Args:
        df: DataFrame con los datos
        column: Nombre de la columna categórica
        top_n: Número de categorías principales a mostrar
    """
    value_counts = df[column].value_counts().head(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    value_counts.plot(kind='barh', ax=ax, color='lightgreen', edgecolor='black')
    ax.set_xlabel('Frecuencia')
    ax.set_ylabel(column)
    ax.set_title(f'Distribución de {column} (Top {top_n})')
    ax.grid(axis='x', alpha=0.3)
    
    # Añadir valores en las barras
    for i, v in enumerate(value_counts):
        ax.text(v + 0.5, i, str(v), va='center')
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def plot_scatter(df: pd.DataFrame, x_col: str, y_col: str, hue_col: str = None):
    """
    Crea un gráfico de dispersión
    
    Args:
        df: DataFrame con los datos
        x_col: Columna para eje X
        y_col: Columna para eje Y
        hue_col: Columna para colorear por categoría (opcional)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if hue_col and hue_col in df.columns:
        unique_values = df[hue_col].unique()
        colors = plt.cm.viridis(np.linspace(0, 1, len(unique_values)))
        
        for idx, value in enumerate(unique_values):
            mask = df[hue_col] == value
            ax.scatter(
                df.loc[mask, x_col],
                df.loc[mask, y_col],
                label=str(value),
                alpha=0.6,
                color=colors[idx],
                s=50
            )
        ax.legend(title=hue_col)
    else:
        ax.scatter(df[x_col], df[y_col], alpha=0.6, s=50, color='steelblue')
    
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f'{y_col} vs {x_col}')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def plot_pairplot(df: pd.DataFrame, hue_col: str = None, columns: list = None):
    """
    Crea un pairplot para analizar relaciones entre variables
    
    Args:
        df: DataFrame con los datos
        hue_col: Columna para colorear por categoría
        columns: Lista de columnas a incluir (None = todas las numéricas)
    """
    if columns:
        plot_df = df[columns + ([hue_col] if hue_col else [])]
    else:
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if hue_col and hue_col not in numeric_cols:
            plot_df = df[numeric_cols + [hue_col]]
        else:
            plot_df = df[numeric_cols]
    
    if plot_df.select_dtypes(include=['float64', 'int64']).shape[1] < 2:
        st.warning("⚠️ Se necesitan al menos 2 variables numéricas para el pairplot")
        return
    
    fig = sns.pairplot(plot_df, hue=hue_col, diag_kind='kde', plot_kws={'alpha': 0.6})
    st.pyplot(fig)
    plt.close()


def plot_before_after_comparison(df_before: pd.DataFrame, df_after: pd.DataFrame, column: str):
    """
    Compara la distribución de una variable antes y después del procesamiento
    
    Args:
        df_before: DataFrame original
        df_after: DataFrame procesado
        column: Columna a comparar
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Antes
    ax1.hist(df_before[column].dropna(), bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
    ax1.set_title(f'{column} - Original')
    ax1.set_xlabel(column)
    ax1.set_ylabel('Frecuencia')
    ax1.grid(alpha=0.3)
    
    # Después
    ax2.hist(df_after[column].dropna(), bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
    ax2.set_title(f'{column} - Procesado')
    ax2.set_xlabel(column)
    ax2.set_ylabel('Frecuencia')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()