"""
Componente de Tablas - Visualización de datos tabulares
"""
import streamlit as st
import pandas as pd


def show_dataframe_preview(df: pd.DataFrame, title: str = "📋 Vista Previa del Dataset", n_rows: int = 5):
    """
    Muestra una vista previa del DataFrame
    
    Args:
        df: DataFrame a mostrar
        title: Título de la tabla
        n_rows: Número de filas a mostrar
    """
    st.markdown(f"### {title}")
    st.dataframe(df.head(n_rows), use_container_width=True)


def show_dataframe_info(df: pd.DataFrame):
    """
    Muestra información detallada del DataFrame similar a df.info()
    
    Args:
        df: DataFrame a analizar
    """
    st.markdown("### 📊 Información del Dataset")
    
    info_data = {
        'Columna': df.columns,
        'Tipo de Dato': df.dtypes.values,
        'Valores No Nulos': [df[col].count() for col in df.columns],
        'Valores Nulos': [df[col].isnull().sum() for col in df.columns],
        '% Nulos': [f"{(df[col].isnull().sum()/len(df)*100):.1f}%" for col in df.columns]
    }
    
    info_df = pd.DataFrame(info_data)
    st.dataframe(info_df, use_container_width=True)


def show_statistical_summary(df: pd.DataFrame):
    """
    Muestra estadísticas descriptivas del DataFrame
    
    Args:
        df: DataFrame a analizar
    """
    st.markdown("### 📈 Estadísticas Descriptivas")
    
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    
    if numeric_df.empty:
        st.warning("⚠️ No hay variables numéricas para mostrar estadísticas")
        return
    
    st.dataframe(numeric_df.describe().T, use_container_width=True)


def show_categorical_summary(df: pd.DataFrame):
    """
    Muestra resumen de variables categóricas
    
    Args:
        df: DataFrame a analizar
    """
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    if len(categorical_cols) == 0:
        st.info("ℹ️ No hay variables categóricas en el dataset")
        return
    
    st.markdown("### 🏷️ Resumen de Variables Categóricas")
    
    summary_data = []
    
    for col in categorical_cols:
        unique_count = df[col].nunique()
        most_common = df[col].mode()[0] if len(df[col].mode()) > 0 else 'N/A'
        most_common_freq = df[col].value_counts().iloc[0] if len(df[col].value_counts()) > 0 else 0
        
        summary_data.append({
            'Columna': col,
            'Valores Únicos': unique_count,
            'Valor Más Común': most_common,
            'Frecuencia': most_common_freq,
            'Valores Nulos': df[col].isnull().sum()
        })
    
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True)


def show_duplicates_info(df: pd.DataFrame):
    """
    Muestra información sobre duplicados
    
    Args:
        df: DataFrame a analizar
    """
    duplicates = df.duplicated()
    n_duplicates = duplicates.sum()
    
    st.markdown("### 🔄 Análisis de Duplicados")
    
    if n_duplicates > 0:
        st.warning(f"⚠️ Se encontraron {n_duplicates} filas duplicadas ({n_duplicates/len(df)*100:.2f}% del total)")
        
        with st.expander("Ver filas duplicadas"):
            st.dataframe(df[duplicates], use_container_width=True)
    else:
        st.success("✅ No se encontraron filas duplicadas")


def show_value_counts(df: pd.DataFrame, column: str, top_n: int = 10):
    """
    Muestra el conteo de valores para una columna específica
    
    Args:
        df: DataFrame con los datos
        column: Nombre de la columna
        top_n: Número de valores principales a mostrar
    """
    st.markdown(f"### 🔢 Distribución de Valores: {column}")
    
    value_counts = df[column].value_counts().head(top_n)
    
    value_counts_df = pd.DataFrame({
        'Valor': value_counts.index,
        'Frecuencia': value_counts.values,
        'Porcentaje': (value_counts.values / len(df) * 100).round(2)
    })
    
    st.dataframe(value_counts_df, use_container_width=True)


def show_missing_data_table(df: pd.DataFrame):
    """
    Muestra una tabla detallada de datos faltantes
    
    Args:
        df: DataFrame a analizar
    """
    st.markdown("### ⚠️ Análisis de Datos Faltantes")
    
    missing_data = pd.DataFrame({
        'Columna': df.columns,
        'Valores Nulos': [df[col].isnull().sum() for col in df.columns],
        'Porcentaje': [f"{(df[col].isnull().sum()/len(df)*100):.2f}%" for col in df.columns],
        'Tipo de Dato': df.dtypes.values
    })
    
    missing_data = missing_data[missing_data['Valores Nulos'] > 0].sort_values('Valores Nulos', ascending=False)
    
    if len(missing_data) > 0:
        st.dataframe(missing_data, use_container_width=True)
    else:
        st.success("✅ No hay valores faltantes en el dataset")


def show_comparison_table(df1: pd.DataFrame, df2: pd.DataFrame, 
                         label1: str = "Original", label2: str = "Procesado"):
    """
    Muestra una tabla comparativa entre dos DataFrames
    
    Args:
        df1: Primer DataFrame
        df2: Segundo DataFrame
        label1: Etiqueta para el primer DataFrame
        label2: Etiqueta para el segundo DataFrame
    """
    st.markdown(f"### 📊 Comparación: {label1} vs {label2}")
    
    comparison_data = {
        'Métrica': [
            'Número de Filas',
            'Número de Columnas',
            'Valores Nulos',
            'Filas Duplicadas',
            'Memoria Usada (MB)'
        ],
        label1: [
            len(df1),
            len(df1.columns),
            df1.isnull().sum().sum(),
            df1.duplicated().sum(),
            f"{df1.memory_usage(deep=True).sum() / 1024**2:.2f}"
        ],
        label2: [
            len(df2),
            len(df2.columns),
            df2.isnull().sum().sum(),
            df2.duplicated().sum(),
            f"{df2.memory_usage(deep=True).sum() / 1024**2:.2f}"
        ]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True)


def show_encoding_summary(original_cols: list, encoded_cols: list):
    """
    Muestra un resumen del proceso de codificación
    
    Args:
        original_cols: Lista de columnas originales
        encoded_cols: Lista de columnas después de codificación
    """
    st.markdown("### 🔢 Resumen de Codificación")
    
    new_cols = set(encoded_cols) - set(original_cols)
    removed_cols = set(original_cols) - set(encoded_cols)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### ➕ Columnas Añadidas")
        if new_cols:
            for col in sorted(new_cols):
                st.write(f"- `{col}`")
        else:
            st.info("No se añadieron columnas nuevas")
    
    with col2:
        st.markdown("#### ➖ Columnas Eliminadas")
        if removed_cols:
            for col in sorted(removed_cols):
                st.write(f"- `{col}`")
        else:
            st.info("No se eliminaron columnas")


def show_outliers_table(df: pd.DataFrame, column: str, method: str = 'iqr'):
    """
    Muestra una tabla con los outliers detectados
    
    Args:
        df: DataFrame con los datos
        column: Columna a analizar
        method: Método de detección ('iqr' o 'zscore')
    """
    st.markdown(f"### 🎯 Outliers en '{column}'")
    
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        
        st.info(f"Rango válido (IQR): [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    else:  # zscore
        from scipy import stats
        z_scores = stats.zscore(df[column].dropna())
        outliers = df[abs(z_scores) > 3]
        
        st.info("Outliers: valores con |Z-score| > 3")
    
    if len(outliers) > 0:
        st.warning(f"⚠️ Se encontraron {len(outliers)} outliers ({len(outliers)/len(df)*100:.2f}% del total)")
        st.dataframe(outliers, use_container_width=True)
    else:
        st.success("✅ No se detectaron outliers")