"""
Splitter - División de datos en conjuntos de entrenamiento y prueba
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple


def split_data(df: pd.DataFrame,
              target_column: str,
              test_size: float = 0.3,
              random_state: int = 42,
              stratify: bool = False) -> Tuple:
    """
    Divide el dataset en conjuntos de entrenamiento y prueba
    
    Args:
        df: DataFrame completo
        target_column: Nombre de la columna objetivo
        test_size: Proporción del conjunto de prueba (0.0 a 1.0)
        random_state: Semilla para reproducibilidad
        stratify: Si True, mantiene la proporción de clases
        
    Returns:
        Tuple (X_train, X_test, y_train, y_test)
    """
    if target_column not in df.columns:
        raise ValueError(f"Columna objetivo '{target_column}' no encontrada en el DataFrame")
    
    # Separar características (X) y variable objetivo (y)
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    print(f"📊 Separando datos:")
    print(f"   • Características (X): {X.shape}")
    print(f"   • Variable objetivo (y): {y.shape}")
    
    # Estratificación
    stratify_param = y if stratify else None
    if stratify:
        print(f"   • Estratificación: Activada")
    
    # División
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )
    
    print(f"\n✅ División completada:")
    print(f"   • Entrenamiento: {len(X_train)} muestras ({(1-test_size)*100:.0f}%)")
    print(f"   • Prueba: {len(X_test)} muestras ({test_size*100:.0f}%)")
    print(f"   • Random State: {random_state}")
    
    # Mostrar distribución de clases si es clasificación
    if y.dtype in ['object', 'int64'] and y.nunique() <= 10:
        print(f"\n📊 Distribución de clases:")
        print("   Entrenamiento:")
        for val, count in y_train.value_counts().items():
            print(f"      {val}: {count} ({count/len(y_train)*100:.1f}%)")
        print("   Prueba:")
        for val, count in y_test.value_counts().items():
            print(f"      {val}: {count} ({count/len(y_test)*100:.1f}%)")
    
    return X_train, X_test, y_train, y_test


def split_features_target(df: pd.DataFrame, 
                         target_column: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separa características y variable objetivo sin dividir en train/test
    
    Args:
        df: DataFrame completo
        target_column: Nombre de la columna objetivo
        
    Returns:
        Tuple (X, y)
    """
    if target_column not in df.columns:
        raise ValueError(f"Columna objetivo '{target_column}' no encontrada")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    print(f"✅ Características y objetivo separados:")
    print(f"   • X: {X.shape}")
    print(f"   • y: {y.shape}")
    
    return X, y


def get_split_info(X_train, X_test, y_train, y_test) -> dict:
    """
    Obtiene información detallada sobre la división de datos
    
    Args:
        X_train, X_test, y_train, y_test: Conjuntos divididos
        
    Returns:
        Diccionario con información de la división
    """
    total_samples = len(X_train) + len(X_test)
    
    info = {
        'total_samples': total_samples,
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'train_percentage': (len(X_train) / total_samples) * 100,
        'test_percentage': (len(X_test) / total_samples) * 100,
        'n_features': X_train.shape[1],
        'feature_names': list(X_train.columns) if hasattr(X_train, 'columns') else None
    }
    
    # Información sobre la variable objetivo
    if hasattr(y_train, 'dtype'):
        info['target_type'] = str(y_train.dtype)
        info['n_classes'] = y_train.nunique() if y_train.dtype in ['object', 'int64'] else None
    
    print("📋 Información de la División:")
    print(f"   • Total de muestras: {info['total_samples']}")
    print(f"   • Entrenamiento: {info['train_samples']} ({info['train_percentage']:.1f}%)")
    print(f"   • Prueba: {info['test_samples']} ({info['test_percentage']:.1f}%)")
    print(f"   • Número de características: {info['n_features']}")
    
    return info


def validate_split(X_train, X_test, y_train, y_test) -> bool:
    """
    Valida que la división se haya realizado correctamente
    
    Args:
        X_train, X_test, y_train, y_test: Conjuntos divididos
        
    Returns:
        True si la división es válida
    """
    checks = []
    
    # Check 1: No hay filas vacías
    check1 = len(X_train) > 0 and len(X_test) > 0
    checks.append(("Conjuntos no vacíos", check1))
    
    # Check 2: Mismo número de características
    check2 = X_train.shape[1] == X_test.shape[1]
    checks.append(("Mismo número de características", check2))
    
    # Check 3: Coherencia entre X e y
    check3 = len(X_train) == len(y_train) and len(X_test) == len(y_test)
    checks.append(("Coherencia X-y", check3))
    
    # Check 4: Sin valores nulos en índices
    if hasattr(X_train, 'index'):
        check4 = not X_train.index.duplicated().any() and not X_test.index.duplicated().any()
        checks.append(("Índices únicos", check4))
    
    print("✅ Validación de la División:")
    for check_name, result in checks:
        status = "✅" if result else "❌"
        print(f"   {status} {check_name}")
    
    return all(result for _, result in checks)


def create_stratified_split(df: pd.DataFrame,
                           target_column: str,
                           n_splits: int = 1,
                           test_size: float = 0.3,
                           random_state: int = 42):
    """
    Crea divisiones estratificadas para validación cruzada
    
    Args:
        df: DataFrame completo
        target_column: Nombre de la columna objetivo
        n_splits: Número de divisiones (para K-Fold)
        test_size: Proporción de prueba
        random_state: Semilla
        
    Returns:
        Lista de tuples (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import StratifiedKFold
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    if n_splits == 1:
        # División simple estratificada
        return [split_data(df, target_column, test_size, random_state, stratify=True)]
    
    else:
        # K-Fold estratificado
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = []
        
        for train_idx, test_idx in skf.split(X, y):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]
            
            splits.append((X_train, X_test, y_train, y_test))
        
        print(f"✅ Creadas {n_splits} divisiones estratificadas")
        return splits