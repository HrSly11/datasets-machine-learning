"""
Scaler - Normalización y estandarización de datos
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import List, Tuple, Union


def standardize(df: pd.DataFrame, 
               columns: List[str] = None,
               return_scaler: bool = False) -> Union[pd.DataFrame, Tuple]:
    """
    Estandariza variables numéricas (media=0, std=1)
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a estandarizar (None = todas las numéricas)
        return_scaler: Si True, retorna también el scaler ajustado
        
    Returns:
        DataFrame estandarizado o tuple (DataFrame, scaler)
    """
    df_scaled = df.copy()
    
    # Si no se especifican columnas, usar todas las numéricas
    if columns is None:
        columns = df_scaled.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    # ⚠️ CRÍTICO: Filtrar solo columnas que existen
    existing_columns = [col for col in columns if col in df_scaled.columns]
    
    if not existing_columns:
        print("⚠️ No hay columnas numéricas para estandarizar")
        return (df_scaled, None) if return_scaler else df_scaled
    
    # Advertir si faltaron columnas
    missing_columns = [col for col in columns if col not in df_scaled.columns]
    if missing_columns:
        print(f"⚠️ Columnas no encontradas: {missing_columns}")
    
    print(f"📏 Estandarizando {len(existing_columns)} columnas")
    print(f"   Columnas: {existing_columns}")
    
    # Crear y ajustar el scaler SOLO en columnas existentes
    scaler = StandardScaler()
    df_scaled[existing_columns] = scaler.fit_transform(df_scaled[existing_columns])
    
    print("✅ Estandarización completada")
    print(f"   Media aproximada: {df_scaled[existing_columns].mean().mean():.6f}")
    print(f"   Std aproximada: {df_scaled[existing_columns].std().mean():.6f}")
    
    if return_scaler:
        return df_scaled, scaler
    return df_scaled


def normalize(df: pd.DataFrame,
             columns: List[str] = None,
             feature_range: Tuple[float, float] = (0, 1),
             return_scaler: bool = False) -> Union[pd.DataFrame, Tuple]:
    """
    Normaliza variables numéricas a un rango específico
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a normalizar (None = todas las numéricas)
        feature_range: Rango objetivo (min, max)
        return_scaler: Si True, retorna también el scaler ajustado
        
    Returns:
        DataFrame normalizado o tuple (DataFrame, scaler)
    """
    df_scaled = df.copy()
    
    # Si no se especifican columnas, usar todas las numéricas
    if columns is None:
        columns = df_scaled.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    # ⚠️ CRÍTICO: Filtrar solo columnas que existen
    existing_columns = [col for col in columns if col in df_scaled.columns]
    
    if not existing_columns:
        print("⚠️ No hay columnas numéricas para normalizar")
        return (df_scaled, None) if return_scaler else df_scaled
    
    # Advertir si faltaron columnas
    missing_columns = [col for col in columns if col not in df_scaled.columns]
    if missing_columns:
        print(f"⚠️ Columnas no encontradas: {missing_columns}")
    
    print(f"📏 Normalizando {len(existing_columns)} columnas a rango {feature_range}")
    print(f"   Columnas: {existing_columns}")
    
    # Crear y ajustar el scaler SOLO en columnas existentes
    scaler = MinMaxScaler(feature_range=feature_range)
    df_scaled[existing_columns] = scaler.fit_transform(df_scaled[existing_columns])
    
    print("✅ Normalización completada")
    print(f"   Min: {df_scaled[existing_columns].min().min():.6f}")
    print(f"   Max: {df_scaled[existing_columns].max().max():.6f}")
    
    if return_scaler:
        return df_scaled, scaler
    return df_scaled


def min_max_scale(df: pd.DataFrame,
                  columns: List[str] = None,
                  feature_range: Tuple[float, float] = (0, 1),
                  return_scaler: bool = False) -> Union[pd.DataFrame, Tuple]:
    """
    Alias para normalize() - Normaliza usando MinMaxScaler
    (Para compatibilidad con diferentes nombres de función)
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a normalizar
        feature_range: Rango objetivo (min, max)
        return_scaler: Si True, retorna también el scaler ajustado
        
    Returns:
        DataFrame normalizado o tuple (DataFrame, scaler)
    """
    return normalize(df, columns, feature_range, return_scaler)


def robust_scale(df: pd.DataFrame,
                columns: List[str] = None,
                return_scaler: bool = False) -> Union[pd.DataFrame, Tuple]:
    """
    Aplica RobustScaler (resistente a outliers)
    Usa mediana y rango intercuartílico en lugar de media y std
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a escalar (None = todas las numéricas)
        return_scaler: Si True, retorna también el scaler ajustado
        
    Returns:
        DataFrame escalado o tuple (DataFrame, scaler)
    """
    df_scaled = df.copy()
    
    # Si no se especifican columnas, usar todas las numéricas
    if columns is None:
        columns = df_scaled.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    # ⚠️ CRÍTICO: Filtrar solo columnas que existen
    existing_columns = [col for col in columns if col in df_scaled.columns]
    
    if not existing_columns:
        print("⚠️ No hay columnas numéricas para escalar")
        return (df_scaled, None) if return_scaler else df_scaled
    
    # Advertir si faltaron columnas
    missing_columns = [col for col in columns if col not in df_scaled.columns]
    if missing_columns:
        print(f"⚠️ Columnas no encontradas: {missing_columns}")
    
    print(f"📏 Aplicando RobustScaler a {len(existing_columns)} columnas")
    print(f"   Columnas: {existing_columns}")
    
    # Crear y ajustar el scaler SOLO en columnas existentes
    scaler = RobustScaler()
    df_scaled[existing_columns] = scaler.fit_transform(df_scaled[existing_columns])
    
    print("✅ Escalado robusto completado")
    
    if return_scaler:
        return df_scaled, scaler
    return df_scaled


def scale_dataframe(df: pd.DataFrame,
                   method: str = 'standard',
                   columns: List[str] = None,
                   **kwargs) -> pd.DataFrame:
    """
    Escala un DataFrame usando el método especificado
    
    Args:
        df: DataFrame original
        method: Método de escalado ('standard', 'minmax', 'robust')
        columns: Lista de columnas a escalar (None = todas las numéricas)
        **kwargs: Argumentos adicionales para el método de escalado
        
    Returns:
        DataFrame escalado
    """
    print(f"🔧 Aplicando escalado con método: '{method}'")
    
    if method == 'standard':
        return standardize(df, columns, **kwargs)
    
    elif method == 'minmax':
        return normalize(df, columns, **kwargs)
    
    elif method == 'robust':
        return robust_scale(df, columns, **kwargs)
    
    else:
        print(f"⚠️ Método '{method}' no reconocido. Opciones: 'standard', 'minmax', 'robust'")
        print("   Retornando DataFrame original sin escalar")
        return df.copy()


def get_scaling_statistics(df_original: pd.DataFrame,
                          df_scaled: pd.DataFrame,
                          columns: List[str] = None) -> pd.DataFrame:
    """
    Obtiene estadísticas comparativas antes y después del escalado
    
    Args:
        df_original: DataFrame original
        df_scaled: DataFrame escalado
        columns: Columnas a comparar (None = todas las numéricas)
        
    Returns:
        DataFrame con estadísticas comparativas
    """
    if columns is None:
        columns = df_original.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    stats = []
    
    for col in columns:
        if col in df_original.columns and col in df_scaled.columns:
            stats.append({
                'Columna': col,
                'Original_Mean': df_original[col].mean(),
                'Scaled_Mean': df_scaled[col].mean(),
                'Original_Std': df_original[col].std(),
                'Scaled_Std': df_scaled[col].std(),
                'Original_Min': df_original[col].min(),
                'Scaled_Min': df_scaled[col].min(),
                'Original_Max': df_original[col].max(),
                'Scaled_Max': df_scaled[col].max()
            })
    
    if stats:
        stats_df = pd.DataFrame(stats)
        
        print("📊 Estadísticas de Escalado:")
        print(stats_df.to_string(index=False))
        
        return stats_df
    else:
        print("⚠️ No hay columnas para comparar")
        return pd.DataFrame()


def inverse_transform(df_scaled: pd.DataFrame,
                     scaler: Union[StandardScaler, MinMaxScaler, RobustScaler],
                     columns: List[str]) -> pd.DataFrame:
    """
    Revierte el escalado para obtener valores originales
    
    Args:
        df_scaled: DataFrame escalado
        scaler: Scaler ajustado previamente
        columns: Columnas a revertir
        
    Returns:
        DataFrame con valores originales
    """
    df_original = df_scaled.copy()
    
    if scaler is None:
        print("⚠️ No se proporcionó un scaler válido")
        return df_original
    
    # Filtrar solo columnas que existen
    existing_columns = [col for col in columns if col in df_scaled.columns]
    
    if not existing_columns:
        print("⚠️ No hay columnas para revertir")
        return df_original
    
    try:
        df_original[existing_columns] = scaler.inverse_transform(df_scaled[existing_columns])
        print("✅ Transformación inversa completada")
    except Exception as e:
        print(f"❌ Error en transformación inversa: {str(e)}")
    
    return df_original


if __name__ == "__main__":
    # Pruebas
    print("🧪 Probando módulo scaler...\n")
    
    # Crear datos de prueba
    np.random.seed(42)
    df_test = pd.DataFrame({
        'A': np.random.randn(100) * 10 + 50,
        'B': np.random.randn(100) * 5 + 20,
        'C': np.random.exponential(2, 100),
        'target': np.random.randint(0, 2, 100)  # No debe escalarse
    })
    
    print("📊 Dataset original:")
    print(df_test.describe())
    
    print("\n" + "="*70)
    print("Probando standardize()...")
    df_std = standardize(df_test, columns=['A', 'B', 'C'])
    print(df_std[['A', 'B', 'C']].describe())
    print(f"✅ Target intacto: {(df_test['target'] == df_std['target']).all()}")
    
    print("\n" + "="*70)
    print("Probando normalize()...")
    df_norm = normalize(df_test, columns=['A', 'B', 'C'])
    print(df_norm[['A', 'B', 'C']].describe())
    print(f"✅ Target intacto: {(df_test['target'] == df_norm['target']).all()}")