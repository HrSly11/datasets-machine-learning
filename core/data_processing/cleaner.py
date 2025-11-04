"""
Cleaner - Limpieza de datos
"""
import pandas as pd
import numpy as np
from typing import List, Union


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Elimina columnas del DataFrame
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a eliminar
        
    Returns:
        DataFrame sin las columnas especificadas
    """
    df_clean = df.copy()
    
    # Filtrar solo las columnas que existen
    existing_cols = [col for col in columns if col in df_clean.columns]
    
    if existing_cols:
        df_clean = df_clean.drop(columns=existing_cols)
        print(f"✅ Columnas eliminadas: {existing_cols}")
    else:
        print("⚠️ No se encontraron columnas para eliminar")
    
    return df_clean


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina filas duplicadas
    
    Args:
        df: DataFrame original
        
    Returns:
        DataFrame sin duplicados
    """
    df_clean = df.copy()
    n_duplicates = df_clean.duplicated().sum()
    
    if n_duplicates > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"✅ Eliminados {n_duplicates} duplicados ({n_duplicates/len(df)*100:.2f}%)")
    else:
        print("✅ No se encontraron duplicados")
    
    return df_clean


def handle_missing_values(df: pd.DataFrame, 
                         strategy: dict = None,
                         default_strategy: str = 'mean') -> pd.DataFrame:
    """
    Maneja valores faltantes según estrategia especificada
    
    Args:
        df: DataFrame con valores faltantes
        strategy: Diccionario {columna: estrategia}
                 Estrategias: 'mean', 'median', 'mode', 'drop', 'fill_value'
        default_strategy: Estrategia por defecto si no se especifica
        
    Returns:
        DataFrame con valores faltantes tratados
    """
    df_clean = df.copy()
    missing_before = df_clean.isnull().sum().sum()
    
    if missing_before == 0:
        print("✅ No hay valores faltantes")
        return df_clean
    
    print(f"📊 Valores faltantes encontrados: {missing_before}")
    
    # Si no se especifica estrategia, usar default para todas las columnas
    if strategy is None:
        strategy = {}
    
    for column in df_clean.columns:
        if df_clean[column].isnull().sum() > 0:
            # Obtener estrategia para esta columna
            col_strategy = strategy.get(column, default_strategy)
            
            if col_strategy == 'mean':
                if df_clean[column].dtype in ['float64', 'int64']:
                    fill_value = df_clean[column].mean()
                    df_clean[column].fillna(fill_value, inplace=True)
                    print(f"   • {column}: rellenado con media ({fill_value:.2f})")
            
            elif col_strategy == 'median':
                if df_clean[column].dtype in ['float64', 'int64']:
                    fill_value = df_clean[column].median()
                    df_clean[column].fillna(fill_value, inplace=True)
                    print(f"   • {column}: rellenado con mediana ({fill_value:.2f})")
            
            elif col_strategy == 'mode':
                fill_value = df_clean[column].mode()[0]
                df_clean[column].fillna(fill_value, inplace=True)
                print(f"   • {column}: rellenado con moda ({fill_value})")
            
            elif col_strategy == 'drop':
                df_clean = df_clean.dropna(subset=[column])
                print(f"   • {column}: filas con nulos eliminadas")
            
            elif isinstance(col_strategy, (int, float, str)):
                df_clean[column].fillna(col_strategy, inplace=True)
                print(f"   • {column}: rellenado con valor {col_strategy}")
    
    missing_after = df_clean.isnull().sum().sum()
    print(f"✅ Limpieza completada: {missing_before - missing_after} valores tratados")
    
    return df_clean


def detect_outliers_iqr(df: pd.DataFrame, 
                        column: str, 
                        threshold: float = 1.5) -> pd.Series:
    """
    Detecta outliers usando el método IQR
    
    Args:
        df: DataFrame
        column: Nombre de la columna
        threshold: Multiplicador del IQR (típicamente 1.5)
        
    Returns:
        Series booleana indicando outliers
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - threshold * IQR
    upper_bound = Q3 + threshold * IQR
    
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    
    n_outliers = outliers.sum()
    if n_outliers > 0:
        print(f"📊 {column}: {n_outliers} outliers detectados ({n_outliers/len(df)*100:.2f}%)")
        print(f"   Rango válido: [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    return outliers


def detect_outliers_zscore(df: pd.DataFrame, 
                          column: str, 
                          threshold: float = 3) -> pd.Series:
    """
    Detecta outliers usando el método Z-score
    
    Args:
        df: DataFrame
        column: Nombre de la columna
        threshold: Umbral de desviación estándar (típicamente 3)
        
    Returns:
        Series booleana indicando outliers
    """
    mean = df[column].mean()
    std = df[column].std()
    
    z_scores = np.abs((df[column] - mean) / std)
    outliers = z_scores > threshold
    
    n_outliers = outliers.sum()
    if n_outliers > 0:
        print(f"📊 {column}: {n_outliers} outliers detectados ({n_outliers/len(df)*100:.2f}%)")
    
    return outliers


def remove_outliers(df: pd.DataFrame, 
                   columns: List[str], 
                   method: str = 'iqr',
                   threshold: float = None) -> pd.DataFrame:
    """
    Elimina outliers de columnas específicas
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a analizar
        method: Método de detección ('iqr' o 'zscore')
        threshold: Umbral personalizado
        
    Returns:
        DataFrame sin outliers
    """
    df_clean = df.copy()
    initial_rows = len(df_clean)
    
    # Thresholds por defecto
    if threshold is None:
        threshold = 1.5 if method == 'iqr' else 3
    
    for column in columns:
        if column not in df_clean.columns:
            continue
        
        if df_clean[column].dtype not in ['float64', 'int64']:
            continue
        
        # Detectar outliers
        if method == 'iqr':
            outliers = detect_outliers_iqr(df_clean, column, threshold)
        elif method == 'zscore':
            outliers = detect_outliers_zscore(df_clean, column, threshold)
        else:
            print(f"⚠️ Método '{method}' no reconocido. Usando 'iqr'")
            outliers = detect_outliers_iqr(df_clean, column, threshold)
        
        # Eliminar outliers
        df_clean = df_clean[~outliers]
    
    removed_rows = initial_rows - len(df_clean)
    if removed_rows > 0:
        print(f"✅ Eliminadas {removed_rows} filas con outliers ({removed_rows/initial_rows*100:.2f}%)")
    else:
        print("✅ No se eliminaron outliers")
    
    return df_clean


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Verifica la calidad de los datos
    
    Args:
        df: DataFrame a analizar
        
    Returns:
        Diccionario con métricas de calidad
    """
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'missing_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100),
        'duplicates': df.duplicated().sum(),
        'duplicate_percentage': (df.duplicated().sum() / len(df) * 100),
        'numeric_columns': len(df.select_dtypes(include=['float64', 'int64']).columns),
        'categorical_columns': len(df.select_dtypes(include=['object', 'category']).columns)
    }
    
    print("📊 Reporte de Calidad de Datos:")
    print(f"   • Total de registros: {quality_report['total_rows']}")
    print(f"   • Total de columnas: {quality_report['total_columns']}")
    print(f"   • Valores faltantes: {quality_report['missing_values']} ({quality_report['missing_percentage']:.2f}%)")
    print(f"   • Duplicados: {quality_report['duplicates']} ({quality_report['duplicate_percentage']:.2f}%)")
    print(f"   • Columnas numéricas: {quality_report['numeric_columns']}")
    print(f"   • Columnas categóricas: {quality_report['categorical_columns']}")
    
    return quality_report