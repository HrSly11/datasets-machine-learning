"""
Encoder - Codificación de variables categóricas
VERSIÓN CORREGIDA
"""
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from typing import List, Dict


def label_encode(df: pd.DataFrame, columns: List[str]) -> tuple:
    """
    Aplica Label Encoding a columnas categóricas
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a codificar
        
    Returns:
        Tuple (DataFrame codificado, diccionario de encoders)
    """
    df_encoded = df.copy()
    encoders = {}
    
    for column in columns:
        if column not in df_encoded.columns:
            print(f"⚠️ Columna '{column}' no encontrada")
            continue
        
        # Crear encoder
        le = LabelEncoder()
        
        # Manejar valores nulos temporalmente
        mask = df_encoded[column].notna()
        df_encoded.loc[mask, column] = le.fit_transform(df_encoded.loc[mask, column])
        
        # Guardar encoder para posible uso futuro
        encoders[column] = le
        
        # Mostrar mapeo
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print(f"✅ {column} codificado: {mapping}")
    
    return df_encoded, encoders


def one_hot_encode(df: pd.DataFrame, 
                   columns: List[str],
                   drop_first: bool = False) -> pd.DataFrame:
    """
    Aplica One-Hot Encoding a columnas categóricas
    ⚠️ VERSIÓN CORREGIDA: Preserva todas las demás columnas
    
    Args:
        df: DataFrame original
        columns: Lista de columnas a codificar
        drop_first: Si True, elimina la primera categoría (evita multicolinealidad)
        
    Returns:
        DataFrame con columnas codificadas
    """
    df_encoded = df.copy()
    
    # Filtrar solo columnas que existen
    existing_columns = [col for col in columns if col in df_encoded.columns]
    missing_columns = [col for col in columns if col not in df_encoded.columns]
    
    if missing_columns:
        print(f"⚠️ Columnas no encontradas: {missing_columns}")
    
    if not existing_columns:
        print("⚠️ No hay columnas para codificar")
        return df_encoded
    
    print(f"🔢 Aplicando One-Hot Encoding a {len(existing_columns)} columnas...")
    
    # ⚠️ CRÍTICO: Usar pd.get_dummies() en lugar de loop manual
    # Esto preserva TODAS las columnas que no se codifican
    df_encoded = pd.get_dummies(
        df_encoded,
        columns=existing_columns,
        drop_first=drop_first,
        dtype=int  # Asegurar que sean enteros 0/1
    )
    
    # Calcular cuántas columnas se crearon
    original_cols = len(df.columns)
    new_cols = len(df_encoded.columns)
    created_cols = new_cols - original_cols + len(existing_columns)
    
    print(f"   • Columnas originales a codificar: {len(existing_columns)}")
    print(f"   • Nuevas columnas creadas: {created_cols}")
    print(f"   • Total de columnas ahora: {new_cols}")
    print(f"✅ One-Hot Encoding completado")
    
    return df_encoded


def onehot_encode(df: pd.DataFrame, 
                 columns: List[str],
                 drop_first: bool = False) -> pd.DataFrame:
    """
    Alias para one_hot_encode (compatibilidad con código antiguo)
    """
    return one_hot_encode(df, columns, drop_first)


def binary_encode(df: pd.DataFrame, 
                 column: str,
                 positive_value: str = None,
                 negative_value: str = None) -> pd.DataFrame:
    """
    Codifica una variable categórica binaria a 0/1
    
    Args:
        df: DataFrame original
        column: Columna a codificar
        positive_value: Valor que se codificará como 1
        negative_value: Valor que se codificará como 0
        
    Returns:
        DataFrame con columna codificada
    """
    df_encoded = df.copy()
    
    if column not in df_encoded.columns:
        print(f"⚠️ Columna '{column}' no encontrada")
        return df_encoded
    
    unique_values = df_encoded[column].unique()
    
    if len(unique_values) > 2:
        print(f"⚠️ {column} tiene más de 2 valores únicos. Usa otro método de encoding.")
        return df_encoded
    
    # Si no se especifican valores, usar los existentes
    if positive_value is None:
        positive_value = unique_values[1] if len(unique_values) > 1 else unique_values[0]
    
    if negative_value is None:
        negative_value = unique_values[0]
    
    # Codificar
    df_encoded[column] = (df_encoded[column] == positive_value).astype(int)
    
    print(f"✅ {column} codificado: {positive_value}=1, {negative_value}=0")
    
    return df_encoded


def encode_categorical_columns(df: pd.DataFrame,
                              method: str = 'onehot',
                              columns: List[str] = None,
                              **kwargs) -> pd.DataFrame:
    """
    Codifica automáticamente columnas categóricas
    
    Args:
        df: DataFrame original
        method: Método de codificación ('onehot', 'label', 'binary')
        columns: Lista de columnas específicas (None = todas las categóricas)
        **kwargs: Argumentos adicionales para el método de encoding
        
    Returns:
        DataFrame con variables codificadas
    """
    df_encoded = df.copy()
    
    # Si no se especifican columnas, usar todas las categóricas
    if columns is None:
        columns = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if not columns:
        print("⚠️ No se encontraron columnas categóricas para codificar")
        return df_encoded
    
    print(f"🔢 Codificando {len(columns)} columnas con método '{method}'")
    
    if method == 'onehot':
        df_encoded = one_hot_encode(df_encoded, columns, **kwargs)
    
    elif method == 'label':
        df_encoded, _ = label_encode(df_encoded, columns)
    
    elif method == 'binary':
        for column in columns:
            df_encoded = binary_encode(df_encoded, column, **kwargs)
    
    else:
        print(f"⚠️ Método '{method}' no reconocido. Opciones: 'onehot', 'label', 'binary'")
    
    return df_encoded


def get_encoding_mapping(df_original: pd.DataFrame, 
                        df_encoded: pd.DataFrame) -> Dict:
    """
    Obtiene un mapeo de las columnas originales a las codificadas
    
    Args:
        df_original: DataFrame antes de codificar
        df_encoded: DataFrame después de codificar
        
    Returns:
        Diccionario con el mapeo
    """
    original_cols = set(df_original.columns)
    encoded_cols = set(df_encoded.columns)
    
    new_cols = encoded_cols - original_cols
    removed_cols = original_cols - encoded_cols
    
    mapping = {
        'original_columns': list(original_cols),
        'encoded_columns': list(encoded_cols),
        'new_columns': list(new_cols),
        'removed_columns': list(removed_cols),
        'total_original': len(original_cols),
        'total_encoded': len(encoded_cols),
        'columns_added': len(new_cols),
        'columns_removed': len(removed_cols)
    }
    
    print("📋 Mapeo de Codificación:")
    print(f"   • Columnas originales: {mapping['total_original']}")
    print(f"   • Columnas codificadas: {mapping['total_encoded']}")
    print(f"   • Columnas añadidas: {mapping['columns_added']}")
    print(f"   • Columnas eliminadas: {mapping['columns_removed']}")
    
    return mapping