"""
Ejercicio 3: Dataset Iris
Clasificación de especies de flores
"""
import pandas as pd
import sys
from pathlib import Path

# Agregar el directorio raíz al path
root_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_path))

from core.data_processing import loader, cleaner, encoder, scaler, splitter
from config.settings import IRIS_CONFIG


def process_iris(test_size: float = None, random_state: int = None) -> dict:
    """
    Procesa el dataset Iris siguiendo todas las etapas
    
    Args:
        test_size: Proporción del conjunto de prueba
        random_state: Semilla para reproducibilidad
        
    Returns:
        Diccionario con todos los resultados del procesamiento
    """
    print("\n" + "="*60)
    print("🌸 EJERCICIO 3: DATASET IRIS")
    print("="*60 + "\n")
    
    # Usar configuración por defecto si no se especifica
    if test_size is None:
        test_size = IRIS_CONFIG['test_size']
    if random_state is None:
        random_state = IRIS_CONFIG['random_state']
    
    # ========== ETAPA 1: CARGA DEL DATASET ==========
    print("📥 ETAPA 1: Carga del Dataset desde sklearn")
    print("-" * 60)
    
    df_features, target_series = loader.load_iris_dataset()
    
    # Combinar características y target en un solo DataFrame
    df_original = df_features.copy()
    df_original['target'] = target_series
    
    print()
    
    # ========== ETAPA 2: EXPLORACIÓN INICIAL ==========
    print("🔍 ETAPA 2: Exploración Inicial")
    print("-" * 60)
    
    info = loader.get_dataset_info(df_original)
    
    print(f"Características: {IRIS_CONFIG['feature_names']}")
    print(f"Clases objetivo: {IRIS_CONFIG['target_names']}")
    
    # Distribución de clases
    print("\n📊 Distribución de clases:")
    for idx, name in enumerate(IRIS_CONFIG['target_names']):
        count = (target_series == idx).sum()
        print(f"   • {name}: {count} muestras ({count/len(target_series)*100:.1f}%)")
    
    # Verificar valores nulos
    print(f"\nValores nulos: {df_original.isnull().sum().sum()}")
    
    print()
    
    # ========== ETAPA 3: LIMPIEZA ==========
    print("🧹 ETAPA 3: Verificación de Datos")
    print("-" * 60)
    
    # El dataset Iris no requiere limpieza, pero verificamos
    print("\nVerificando calidad de datos...")
    quality_report = cleaner.check_data_quality(df_original)
    
    df_cleaned = df_original.copy()
    
    print()
    
    # ========== ETAPA 4: CODIFICACIÓN ==========
    print("🔢 ETAPA 4: Codificación")
    print("-" * 60)
    
    print("\n✅ No se requiere codificación: todas las variables son numéricas")
    df_encoded = df_cleaned.copy()
    
    print()
    
    # ========== ETAPA 5: ESTANDARIZACIÓN ==========
    print("📏 ETAPA 5: Estandarización con StandardScaler")
    print("-" * 60)
    
    # Estandarizar todas las características (excepto target)
    print("\nEstandarizando características...")
    
    feature_columns = [col for col in df_encoded.columns if col != 'target']
    
    df_standardized, scaler_obj = scaler.standardize(
        df_encoded,
        columns=feature_columns,
        return_scaler=True
    )
    
    # Mostrar estadísticas del escalado
    print("\n📊 Estadísticas después de estandarización:")
    stats = scaler.get_scaling_statistics(
        df_encoded[feature_columns],
        df_standardized[feature_columns],
        columns=feature_columns
    )
    
    print()
    
    # ========== ETAPA 6: DIVISIÓN DE DATOS ==========
    print("✂️ ETAPA 6: División en Entrenamiento y Prueba")
    print("-" * 60)
    
    X_train, X_test, y_train, y_test = splitter.split_data(
        df_standardized,
        target_column='target',
        test_size=test_size,
        random_state=random_state,
        stratify=True  # Mantener proporción de clases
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
        'df_standardized': df_standardized.copy(),
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler_obj,
        'feature_names': IRIS_CONFIG['feature_names'],
        'target_names': IRIS_CONFIG['target_names'],
        'config': {
            'test_size': test_size,
            'random_state': random_state
        }
    }
    
    return results


def get_species_statistics(results: dict) -> dict:
    """
    Calcula estadísticas por especie
    
    Args:
        results: Diccionario de resultados del procesamiento
        
    Returns:
        Diccionario con estadísticas por especie
    """
    df = results['df_original']
    
    stats = {}
    
    for idx, species_name in enumerate(IRIS_CONFIG['target_names']):
        species_data = df[df['target'] == idx]
        
        stats[species_name] = {
            'count': len(species_data),
            'sepal_length_mean': species_data['sepal length (cm)'].mean(),
            'sepal_width_mean': species_data['sepal width (cm)'].mean(),
            'petal_length_mean': species_data['petal length (cm)'].mean(),
            'petal_width_mean': species_data['petal width (cm)'].mean()
        }
    
    print("📊 Estadísticas por Especie:")
    print("=" * 60)
    
    for species, data in stats.items():
        print(f"\n{species.upper()}:")
        print(f"   • Muestras: {data['count']}")
        print(f"   • Sepal Length promedio: {data['sepal_length_mean']:.2f} cm")
        print(f"   • Sepal Width promedio: {data['sepal_width_mean']:.2f} cm")
        print(f"   • Petal Length promedio: {data['petal_length_mean']:.2f} cm")
        print(f"   • Petal Width promedio: {data['petal_width_mean']:.2f} cm")
    
    return stats


def plot_features_scatter(results: dict):
    """
    Crea gráfico de dispersión de sepal length vs petal length por especie
    (Esta función se puede llamar desde la UI para generar el gráfico requerido)
    
    Args:
        results: Diccionario de resultados del procesamiento
    """
    import matplotlib.pyplot as plt
    
    df = results['df_standardized'].copy()
    df['target'] = results['df_original']['target']
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Colores para cada especie
    colors = ['red', 'green', 'blue']
    species_names = IRIS_CONFIG['target_names']
    
    # Plotear cada especie
    for idx, (color, species) in enumerate(zip(colors, species_names)):
        mask = df['target'] == idx
        ax.scatter(
            df.loc[mask, 'sepal length (cm)'],
            df.loc[mask, 'petal length (cm)'],
            c=color,
            label=species,
            alpha=0.6,
            s=100,
            edgecolors='black',
            linewidth=0.5
        )
    
    ax.set_xlabel('Sepal Length (cm) - Estandarizado', fontsize=12)
    ax.set_ylabel('Petal Length (cm) - Estandarizado', fontsize=12)
    ax.set_title('Iris Dataset: Sepal Length vs Petal Length por Especie', fontsize=14, fontweight='bold')
    ax.legend(title='Especie', fontsize=10)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    return fig


if __name__ == "__main__":
    # Ejecutar el procesamiento
    results = process_iris()
    
    # Mostrar primeros registros procesados
    print("\n📋 Primeros 10 registros estandarizados:")
    print(results['X_train'].head(10))
    
    print("\n📊 Dimensiones:")
    print(f"   • X_train: {results['X_train'].shape}")
    print(f"   • X_test: {results['X_test'].shape}")
    print(f"   • y_train: {results['y_train'].shape}")
    print(f"   • y_test: {results['y_test'].shape}")
    
    # Estadísticas por especie
    print("\n")
    get_species_statistics(results)
    
    print("\n💡 Para visualizar el gráfico de dispersión requerido,")
    print("   ejecuta: plot_features_scatter(results)")