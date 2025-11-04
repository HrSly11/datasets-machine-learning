"""
Componente de Métricas - Visualización de estadísticas clave
"""
import streamlit as st
import pandas as pd


def show_dataset_metrics(df: pd.DataFrame, title: str = "📊 Métricas del Dataset"):
    """
    Muestra métricas básicas del dataset
    
    Args:
        df: DataFrame a analizar
        title: Título de la sección
    """
    st.markdown(f"### {title}")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total de Registros",
            value=f"{len(df):,}",
            delta=None
        )
    
    with col2:
        st.metric(
            label="Total de Columnas",
            value=len(df.columns)
        )
    
    with col3:
        missing = df.isnull().sum().sum()
        st.metric(
            label="Valores Nulos",
            value=missing,
            delta="OK" if missing == 0 else f"-{missing}"
        )
    
    with col4:
        duplicates = df.duplicated().sum()
        st.metric(
            label="Duplicados",
            value=duplicates,
            delta="OK" if duplicates == 0 else f"-{duplicates}"
        )


def show_split_metrics(X_train, X_test, y_train, y_test):
    """
    Muestra métricas de la división train/test
    
    Args:
        X_train, X_test, y_train, y_test: Conjuntos de datos divididos
    """
    st.markdown("### ✂️ División de Datos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🏋️ Conjunto de Entrenamiento")
        st.metric("Tamaño", f"{len(X_train):,} registros")
        st.metric("Características", len(X_train.columns) if hasattr(X_train, 'columns') else X_train.shape[1])
        st.metric("Porcentaje", f"{len(X_train)/(len(X_train)+len(X_test))*100:.1f}%")
    
    with col2:
        st.markdown("#### 🧪 Conjunto de Prueba")
        st.metric("Tamaño", f"{len(X_test):,} registros")
        st.metric("Características", len(X_test.columns) if hasattr(X_test, 'columns') else X_test.shape[1])
        st.metric("Porcentaje", f"{len(X_test)/(len(X_train)+len(X_test))*100:.1f}%")


def show_processing_summary(original_df: pd.DataFrame, processed_df: pd.DataFrame):
    """
    Muestra un resumen comparativo del procesamiento
    
    Args:
        original_df: DataFrame original
        processed_df: DataFrame procesado
    """
    st.markdown("### 📈 Resumen del Procesamiento")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        rows_removed = len(original_df) - len(processed_df)
        st.metric(
            label="Filas Eliminadas",
            value=rows_removed,
            delta=f"{rows_removed/len(original_df)*100:.1f}% del total"
        )
    
    with col2:
        cols_removed = len(original_df.columns) - len(processed_df.columns)
        st.metric(
            label="Columnas Eliminadas",
            value=cols_removed
        )
    
    with col3:
        nulls_cleaned = original_df.isnull().sum().sum() - processed_df.isnull().sum().sum()
        st.metric(
            label="Nulos Limpiados",
            value=nulls_cleaned,
            delta="✅ Completo" if processed_df.isnull().sum().sum() == 0 else None
        )


def show_column_types(df: pd.DataFrame):
    """
    Muestra la distribución de tipos de columnas
    
    Args:
        df: DataFrame a analizar
    """
    st.markdown("### 🏷️ Tipos de Variables")
    
    type_counts = df.dtypes.value_counts()
    
    cols = st.columns(len(type_counts))
    
    for idx, (dtype, count) in enumerate(type_counts.items()):
        with cols[idx]:
            st.metric(
                label=str(dtype).upper(),
                value=count
            )


def show_missing_data_info(df: pd.DataFrame):
    """
    Muestra información detallada sobre datos faltantes
    
    Args:
        df: DataFrame a analizar
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    
    if len(missing) > 0:
        st.markdown("### ⚠️ Datos Faltantes por Columna")
        
        for col, count in missing.items():
            percentage = (count / len(df)) * 100
            st.metric(
                label=col,
                value=f"{count} valores",
                delta=f"{percentage:.1f}% del total",
                delta_color="inverse"
            )
    else:
        st.success("✅ No hay valores faltantes en el dataset")


def show_correlation_metrics(df: pd.DataFrame, target_col: str = None):
    """
    Muestra métricas de correlación con la variable objetivo
    
    Args:
        df: DataFrame a analizar
        target_col: Nombre de la columna objetivo
    """
    if target_col and target_col in df.columns:
        st.markdown(f"### 🎯 Correlación con '{target_col}'")
        
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        correlations = df[numeric_cols].corr()[target_col].sort_values(ascending=False)
        
        # Excluir la correlación consigo misma
        correlations = correlations[correlations.index != target_col]
        
        # Top 3 correlaciones positivas y negativas
        top_pos = correlations.head(3)
        top_neg = correlations.tail(3)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### ➕ Correlación Positiva")
            for col, corr in top_pos.items():
                st.metric(label=col, value=f"{corr:.3f}")
        
        with col2:
            st.markdown("#### ➖ Correlación Negativa")
            for col, corr in top_neg.items():
                st.metric(label=col, value=f"{corr:.3f}")