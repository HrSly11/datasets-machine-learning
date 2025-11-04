"""
Loader - Funciones para cargar datasets
VERSIÓN CORREGIDA
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Any


def load_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """
    Carga un archivo CSV genérico
    
    Args:
        filepath: Ruta al archivo CSV
        **kwargs: Argumentos adicionales para pd.read_csv
        
    Returns:
        DataFrame con los datos cargados
    """
    path = Path(filepath)
    
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")
    
    df = pd.read_csv(filepath, **kwargs)
    print(f"✅ Dataset cargado: {len(df)} filas, {len(df.columns)} columnas")
    
    return df


def load_titanic(filepath: str) -> pd.DataFrame:
    """
    Carga el dataset de Titanic
    
    Args:
        filepath: Ruta al archivo train.csv
        
    Returns:
        DataFrame con los datos del Titanic
    """
    print(f"📂 Cargando Titanic desde: {filepath}")
    return load_csv(filepath)


def load_student(filepath: str) -> pd.DataFrame:
    """
    Carga el dataset de Student Performance
    
    ⚠️ IMPORTANTE: El CSV de Kaggle usa punto y coma (;) como separador
    
    Args:
        filepath: Ruta al archivo student-mat.csv
        
    Returns:
        DataFrame con los datos de estudiantes
    """
    print(f"📂 Cargando Student Performance desde: {filepath}")
    
    path = Path(filepath)
    
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")
    
    # Intentar leer con diferentes configuraciones
    df = None
    
    # Configuración 1: Punto y coma con encoding latin1
    try:
        df = pd.read_csv(filepath, sep=';', encoding='latin1')
        if len(df.columns) > 5:
            print(f"✅ Dataset Student cargado con separador ';' (latin1)")
            print(f"   Dimensiones: {len(df)} filas x {len(df.columns)} columnas")
            return df
    except Exception as e:
        print(f"   ⚠️ Intento 1 falló: {e}")
    
    # Configuración 2: Punto y coma con encoding utf-8
    try:
        df = pd.read_csv(filepath, sep=';', encoding='utf-8')
        if len(df.columns) > 5:
            print(f"✅ Dataset Student cargado con separador ';' (utf-8)")
            print(f"   Dimensiones: {len(df)} filas x {len(df.columns)} columnas")
            return df
    except Exception as e:
        print(f"   ⚠️ Intento 2 falló: {e}")
    
    # Configuración 3: Coma con engine python
    try:
        df = pd.read_csv(filepath, sep=',', engine='python')
        if len(df.columns) > 5:
            print(f"✅ Dataset Student cargado con separador ','")
            print(f"   Dimensiones: {len(df)} filas x {len(df.columns)} columnas")
            return df
    except Exception as e:
        print(f"   ⚠️ Intento 3 falló: {e}")
    
    # Configuración 4: Detectar automáticamente con engine python
    try:
        df = pd.read_csv(filepath, sep=None, engine='python')
        print(f"✅ Dataset Student cargado (separador detectado automáticamente)")
        print(f"   Dimensiones: {len(df)} filas x {len(df.columns)} columnas")
        return df
    except Exception as e:
        print(f"   ⚠️ Intento 4 falló: {e}")
    
    # Si todo falla
    raise ValueError(f"No se pudo leer el CSV correctamente. Verifica el formato del archivo.")


def load_iris():
    """
    Carga el dataset Iris desde sklearn
    
    Returns:
        DataFrame con características y target
    """
    from sklearn.datasets import load_iris
    
    print("📂 Cargando Iris desde sklearn...")
    
    iris = load_iris()
    
    # Crear DataFrame con las características
    df = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )
    
    # Agregar la columna target
    df['target'] = iris.target
    
    print(f"✅ Dataset cargado: {len(df)} filas, {len(df.columns)} columnas")
    
    return df


def get_dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Obtiene información general del dataset
    
    Args:
        df: DataFrame a analizar
        
    Returns:
        Diccionario con información del dataset
    """
    info = {
        'n_rows': len(df),
        'n_columns': len(df.columns),
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_count': df.isnull().sum().sum(),
        'duplicates': df.duplicated().sum(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2  # En MB
    }
    
    return info


def show_dataset_summary(df: pd.DataFrame, name: str = "Dataset"):
    """
    Muestra un resumen del dataset en consola
    
    Args:
        df: DataFrame a resumir
        name: Nombre del dataset
    """
    print(f"\n{'='*60}")
    print(f"📊 RESUMEN: {name}")
    print('='*60)
    
    info = get_dataset_info(df)
    
    print(f"\n📏 Dimensiones:")
    print(f"   • Filas: {info['n_rows']:,}")
    print(f"   • Columnas: {info['n_columns']}")
    
    print(f"\n📋 Columnas:")
    for col in info['columns']:
        dtype = info['dtypes'][col]
        missing = info['missing_values'][col]
        missing_pct = (missing / info['n_rows'] * 100) if info['n_rows'] > 0 else 0
        print(f"   • {col:20s} [{dtype}] - {missing} nulos ({missing_pct:.1f}%)")
    
    print(f"\n🔍 Información adicional:")
    print(f"   • Duplicados: {info['duplicates']}")
    print(f"   • Valores nulos totales: {info['missing_count']}")
    print(f"   • Memoria: {info['memory_usage']:.2f} MB")
    
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    # Pruebas
    from config.paths import TITANIC_PATH, STUDENT_PATH
    
    print("Probando carga de datasets...\n")
    
    # Titanic
    try:
        df_titanic = load_titanic(TITANIC_PATH)
        show_dataset_summary(df_titanic, "Titanic")
    except Exception as e:
        print(f"❌ Error con Titanic: {e}")
    
    # Student
    try:
        df_student = load_student(STUDENT_PATH)
        show_dataset_summary(df_student, "Student Performance")
    except Exception as e:
        print(f"❌ Error con Student: {e}")
    
    # Iris
    try:
        df_iris = load_iris()
        show_dataset_summary(df_iris, "Iris")
    except Exception as e:
        print(f"❌ Error con Iris: {e}")
        
def load_iris_dataset():
    """
    Carga el dataset Iris desde sklearn
    Retorna características y target por separado
    
    Returns:
        Tuple con (DataFrame de características, Series de target)
    """
    from sklearn.datasets import load_iris
    
    print("📂 Cargando Iris desde sklearn...")
    
    iris = load_iris()
    
    # Crear DataFrame con las características
    df_features = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )
    
    # Crear Series con el target
    target_series = pd.Series(iris.target, name='target')
    
    print(f"✅ Dataset Iris cargado desde sklearn")
    print(f"   Dimensiones: {df_features.shape[0]} filas x {df_features.shape[1]} columnas")
    print(f"   Clases: {iris.target_names}")
    
    return df_features, target_series