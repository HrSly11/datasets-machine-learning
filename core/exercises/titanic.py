"""
Ejercicio 1: Dataset Titanic
Predicción de supervivencia de pasajeros
"""
import pandas as pd
import sys
from pathlib import Path

# Agregar el directorio raíz al path
root_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_path))

from core.data_processing import loader, cleaner, encoder, scaler, splitter
from config.settings import TITANIC_CONFIG
from config.paths import TITANIC_PATH


def process_titanic(test_size: float = None, random_state: int = None) -> dict:
    """
    Procesa el dataset Titanic siguiendo todas las etapas
    
    Args:
        test_size: Proporción del conjunto de prueba
        random_state: Semilla para reproducibilidad
        
    Returns:
        Diccionario con todos los resultados del procesamiento
    """
    print("\n" + "="*60)
    print("🚢 EJERCICIO 1: DATASET TITANIC")
    print("="*60 + "\n")
    
    # Usar configuración por defecto si no se especifica
    if test_size is None:
        test_size = TITANIC_CONFIG['test_size']
    if random_state is None:
        random_state = TITANIC_CONFIG['random_state']
    
    # ========== ETAPA 1: CARGA DEL DATASET ==========
    print("📥 ETAPA 1: Carga del Dataset")
    print("-" * 60)
    
    df_original = loader.load_titanic(TITANIC_PATH)
    print()
    
    # ========== ETAPA 2: EXPLORACIÓN INICIAL ==========
    print("🔍 ETAPA 2: Exploración Inicial")
    print("-" * 60)
    
    info = loader.get_dataset_info(df_original)
    print(f"Columnas: {info['columns']}")
    print(f"Valores faltantes por columna:")
    for col, missing in info['missing_values'].items():
        if missing > 0:
            print(f"   • {col}: {missing} ({missing/info['n_rows']*100:.1f}%)")
    print()
    
    # ========== ETAPA 3: LIMPIEZA DE DATOS ==========
    print("🧹 ETAPA 3: Limpieza de Datos")
    print("-" * 60)
    
    # 3.1: Eliminar columnas irrelevantes
    print("\n3.1. Eliminando columnas irrelevantes...")
    df_cleaned = cleaner.drop_columns(
        df_original, 
        TITANIC_CONFIG['columns_to_drop']
    )
    
    # 3.2: Eliminar duplicados
    print("\n3.2. Verificando duplicados...")
    df_cleaned = cleaner.remove_duplicates(df_cleaned)
    
    # 3.3: Manejar valores nulos
    print("\n3.3. Manejando valores nulos...")
    
    # Estrategia específica para Titanic:
    # - Age: rellenar con la media
    # - Embarked: rellenar con la moda
    # - Fare: rellenar con la mediana (si hay nulos)
    missing_strategy = {
        'Age': 'mean',
        'Embarked': 'mode',
        'Fare': 'median'
    }
    
    df_cleaned = cleaner.handle_missing_values(
        df_cleaned,
        strategy=missing_strategy
    )
    
    print()
    
    # ========== ETAPA 4: CODIFICACIÓN ==========
    print("🔢 ETAPA 4: Codificación de Variables Categóricas")
    print("-" * 60)
    
    # Codificar Sex y Embarked con Label Encoding
    print("\nCodificando variables categóricas...")
    df_encoded, encoders = encoder.label_encode(
        df_cleaned,
        TITANIC_CONFIG['categorical_columns']
    )
    
    print()
    
    # ========== ETAPA 5: ESTANDARIZACIÓN ==========
    print("📏 ETAPA 5: Estandarización de Variables Numéricas")
    print("-" * 60)
    
    # Estandarizar Age y Fare
    print("\nEstandarizando variables numéricas...")
    df_normalized = scaler.standardize(
        df_encoded,
        columns=TITANIC_CONFIG['numeric_columns']
    )
    
    print()
    
    # ========== ETAPA 6: DIVISIÓN DE DATOS ==========
    print("✂️ ETAPA 6: División en Entrenamiento y Prueba")
    print("-" * 60)
    
    X_train, X_test, y_train, y_test = splitter.split_data(
        df_normalized,
        target_column=TITANIC_CONFIG['target_column'],
        test_size=test_size,
        random_state=random_state,
        stratify=True  # Mantener proporción de supervivientes
    )
    
    # Validar la división
    print("\nValidando división...")
    splitter.validate_split(X_train, X_test, y_train, y_test)
    
    print("\n" + "="*60)
    print("✅ PROCESAMIENTO COMPLETADO")
    print("="*60 + "\n")
    
    # Retornar todos los resultados
    results = {
        'df_original': df_original.copy(),
        'df_cleaned': df_cleaned.copy(),
        'df_encoded': df_encoded.copy(),
        'df_normalized': df_normalized.copy(),
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'encoders': encoders,
        'config': {
            'test_size': test_size,
            'random_state': random_state
        }
    }
    
    return results


def get_survival_statistics(results: dict) -> dict:
    """
    Calcula estadísticas de supervivencia
    
    Args:
        results: Diccionario de resultados del procesamiento
        
    Returns:
        Diccionario con estadísticas
    """
    df = results['df_original']
    
    stats = {
        'total_passengers': len(df),
        'survived': df['Survived'].sum(),
        'died': len(df) - df['Survived'].sum(),
        'survival_rate': df['Survived'].mean() * 100,
        'survival_by_class': df.groupby('Pclass')['Survived'].mean() * 100,
        'survival_by_sex': df.groupby('Sex')['Survived'].mean() * 100
    }
    
    return stats


if __name__ == "__main__":
    # Ejecutar el procesamiento
    results = process_titanic()
    
    # Mostrar primeros registros procesados
    print("\n📋 Primeros 5 registros procesados:")
    print(results['X_train'].head())
    
    print("\n📊 Dimensiones:")
    print(f"   • X_train: {results['X_train'].shape}")
    print(f"   • X_test: {results['X_test'].shape}")
    print(f"   • y_train: {results['y_train'].shape}")
    print(f"   • y_test: {results['y_test'].shape}")