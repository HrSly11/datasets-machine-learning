"""
Ejercicio 2: Dataset Student Performance
Predicción de la nota final (G3) de los estudiantes
VERSIÓN COMPLETAMENTE CORREGIDA
"""
import pandas as pd
import sys
from pathlib import Path

# Agregar el directorio raíz al path
root_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_path))

from core.data_processing import loader, cleaner, encoder, scaler, splitter
from config.settings import STUDENT_CONFIG
from config.paths import STUDENT_PATH


def process_student(test_size: float = None, random_state: int = None) -> dict:
    """
    Procesa el dataset Student Performance siguiendo todas las etapas
    
    Args:
        test_size: Proporción del conjunto de prueba
        random_state: Semilla para reproducibilidad
        
    Returns:
        Diccionario con todos los resultados del procesamiento
    """
    print("\n" + "="*60)
    print("📚 EJERCICIO 2: DATASET STUDENT PERFORMANCE")
    print("="*60 + "\n")
    
    # Usar configuración por defecto si no se especifica
    if test_size is None:
        test_size = STUDENT_CONFIG['test_size']
    if random_state is None:
        random_state = STUDENT_CONFIG['random_state']
    
    # ========== ETAPA 1: CARGA DEL DATASET ==========
    print("📥 ETAPA 1: Carga del Dataset")
    print("-" * 60)
    
    df_original = loader.load_student(STUDENT_PATH)
    print(f"✅ Dataset cargado: {df_original.shape}")
    print(f"✅ Columna 'G3' existe: {'G3' in df_original.columns}")
    print()
    
    # ========== ETAPA 2: EXPLORACIÓN INICIAL ==========
    print("🔍 ETAPA 2: Exploración Inicial")
    print("-" * 60)
    
    info = loader.get_dataset_info(df_original)
    
    # Identificar variables categóricas
    categorical_cols = df_original.select_dtypes(include=['object']).columns.tolist()
    print(f"Variables categóricas encontradas: {len(categorical_cols)}")
    
    # Verificar correlación entre G1, G2, G3
    if all(col in df_original.columns for col in ['G1', 'G2', 'G3']):
        print("\n📊 Correlación entre notas:")
        correlation = df_original[['G1', 'G2', 'G3']].corr()
        print(correlation)
    
    print()
    
    # ========== ETAPA 3: LIMPIEZA DE DATOS ==========
    print("🧹 ETAPA 3: Limpieza de Datos")
    print("-" * 60)
    
    # 3.1: Eliminar duplicados
    print("\n3.1. Verificando duplicados...")
    df_cleaned = cleaner.remove_duplicates(df_original)
    print(f"✅ Columna 'G3' existe después de limpiar: {'G3' in df_cleaned.columns}")
    
    # 3.2: Manejar valores nulos si existen
    print("\n3.2. Verificando valores nulos...")
    null_count = df_cleaned.isnull().sum().sum()
    if null_count > 0:
        df_cleaned = cleaner.handle_missing_values(df_cleaned, default_strategy='mode')
    else:
        print("   ✅ No hay valores nulos")
    
    # 3.3: Verificar valores inconsistentes
    print("\n3.3. Verificando valores inconsistentes...")
    
    # Verificar que las notas estén en el rango válido (0-20)
    for grade_col in ['G1', 'G2', 'G3']:
        if grade_col in df_cleaned.columns:
            invalid = ((df_cleaned[grade_col] < 0) | (df_cleaned[grade_col] > 20)).sum()
            if invalid > 0:
                print(f"   ⚠️ {grade_col}: {invalid} valores fuera de rango (0-20)")
                df_cleaned = df_cleaned[
                    (df_cleaned[grade_col] >= 0) & (df_cleaned[grade_col] <= 20)
                ]
            else:
                print(f"   ✅ {grade_col}: todos los valores en rango válido")
    
    print(f"✅ Columna 'G3' existe después de limpieza: {'G3' in df_cleaned.columns}")
    print()
    
    # ========== ETAPA 4: CODIFICACIÓN ==========
    print("🔢 ETAPA 4: One-Hot Encoding de Variables Categóricas")
    print("-" * 60)
    
    # ⚠️ CRÍTICO: Solo codificar columnas categóricas (object)
    # NO incluir columnas numéricas como G1, G2, G3
    categorical_columns = df_cleaned.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\nColumnas categóricas a codificar: {len(categorical_columns)}")
    print(f"   {categorical_columns}")
    
    # Verificar que G3 NO está en las columnas a codificar
    if 'G3' in categorical_columns:
        print("   ❌ ERROR: G3 está marcada como categórica!")
        categorical_columns.remove('G3')
        print("   ✅ G3 removida de la lista de codificación")
    
    print(f"\n🔍 ANTES de codificar:")
    print(f"   df_cleaned.shape: {df_cleaned.shape}")
    print(f"   'G3' existe: {'G3' in df_cleaned.columns}")
    print(f"   Tipo de G3: {df_cleaned['G3'].dtype if 'G3' in df_cleaned.columns else 'N/A'}")
    
    if categorical_columns:
        df_encoded = encoder.one_hot_encode(
            df_cleaned,
            columns=categorical_columns,
            drop_first=True
        )
    else:
        print("   ⚠️ No hay columnas categóricas para codificar")
        df_encoded = df_cleaned.copy()
    
    print(f"\n🔍 DESPUÉS de codificar:")
    print(f"   df_encoded.shape: {df_encoded.shape}")
    print(f"   'G3' existe: {'G3' in df_encoded.columns}")
    print(f"   Tipo de G3: {df_encoded['G3'].dtype if 'G3' in df_encoded.columns else 'N/A'}")
    
    # VERIFICACIÓN CRÍTICA 1
    if 'G3' not in df_encoded.columns:
        print("\n❌ ERROR CRÍTICO: G3 desapareció durante la codificación!")
        print(f"   Columnas antes: {df_cleaned.columns.tolist()}")
        print(f"   Columnas después: {df_encoded.columns.tolist()}")
        print(f"   Columnas perdidas: {set(df_cleaned.columns) - set(df_encoded.columns)}")
        raise ValueError("La columna G3 fue eliminada durante la codificación")
    
    print()
    
    # ========== ETAPA 5: NORMALIZACIÓN ==========
    print("📏 ETAPA 5: Normalización de Variables Numéricas")
    print("-" * 60)
    
    # Identificar columnas numéricas EXCEPTO G3
    print("\nIdentificando variables numéricas...")
    all_numeric_cols = df_encoded.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    print(f"Todas las columnas numéricas: {len(all_numeric_cols)}")
    print(f"   {all_numeric_cols[:10]}...")  # Mostrar solo las primeras 10
    
    # ⚠️ CRÍTICO: Excluir G3 de la normalización
    numeric_cols_to_scale = [col for col in all_numeric_cols if col != 'G3']
    
    print(f"\n📊 Variables a normalizar (sin G3): {len(numeric_cols_to_scale)}")
    if len(numeric_cols_to_scale) <= 10:
        print(f"   {numeric_cols_to_scale}")
    
    print(f"\n🔍 ANTES de normalizar:")
    print(f"   df_encoded.shape: {df_encoded.shape}")
    print(f"   'G3' existe: {'G3' in df_encoded.columns}")
    
    # Normalizar
    if numeric_cols_to_scale:
        df_normalized = scaler.min_max_scale(
            df_encoded,
            columns=numeric_cols_to_scale,
            feature_range=(0, 1)
        )
    else:
        print("   ⚠️ No hay columnas numéricas para normalizar")
        df_normalized = df_encoded.copy()
    
    print(f"\n🔍 DESPUÉS de normalizar:")
    print(f"   df_normalized.shape: {df_normalized.shape}")
    print(f"   'G3' existe: {'G3' in df_normalized.columns}")
    
    # VERIFICACIÓN CRÍTICA 2
    if 'G3' not in df_normalized.columns:
        print("\n❌ ERROR CRÍTICO: G3 desapareció durante la normalización!")
        print(f"   Columnas antes: {len(df_encoded.columns)}")
        print(f"   Columnas después: {len(df_normalized.columns)}")
        print(f"   Columnas perdidas: {set(df_encoded.columns) - set(df_normalized.columns)}")
        raise ValueError("La columna G3 fue eliminada durante la normalización")
    
    print()
    
    # ========== ETAPA 6: DIVISIÓN DE DATOS ==========
    print("✂️ ETAPA 6: División en Entrenamiento y Prueba")
    print("-" * 60)
    
    print(f"\n🔍 Antes de dividir:")
    print(f"   Shape: {df_normalized.shape}")
    print(f"   'G3' existe: {'G3' in df_normalized.columns}")
    
    # Dividir en X (características) e y (objetivo)
    X_train, X_test, y_train, y_test = splitter.split_data(
        df_normalized,
        target_column=STUDENT_CONFIG['target_column'],
        test_size=test_size,
        random_state=random_state,
        stratify=False  # G3 es continua, no estratificamos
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
        'config': {
            'test_size': test_size,
            'random_state': random_state
        },
        # Información adicional para la UI
        'encoded_columns': categorical_columns,
        'scaled_columns': numeric_cols_to_scale,
        'target_column': STUDENT_CONFIG['target_column']
    }
    
    return results


def analyze_grade_correlation(results: dict) -> pd.DataFrame:
    """
    Analiza la correlación entre las notas G1, G2 y G3
    
    Args:
        results: Diccionario de resultados del procesamiento
        
    Returns:
        DataFrame con la matriz de correlación
    """
    df = results['df_original']
    
    if all(col in df.columns for col in ['G1', 'G2', 'G3']):
        correlation = df[['G1', 'G2', 'G3']].corr()
        
        print("📊 RETO ADICIONAL: Análisis de Correlación entre Notas")
        print("=" * 60)
        print("\nMatriz de Correlación:")
        print(correlation)
        
        print("\n💡 Interpretación:")
        print(f"   • Correlación G1-G2: {correlation.loc['G1', 'G2']:.3f}")
        print(f"   • Correlación G1-G3: {correlation.loc['G1', 'G3']:.3f}")
        print(f"   • Correlación G2-G3: {correlation.loc['G2', 'G3']:.3f}")
        
        # Interpretación de la correlación
        g2_g3_corr = correlation.loc['G2', 'G3']
        if g2_g3_corr > 0.8:
            print("\n   ✅ Alta correlación: G2 es un buen predictor de G3")
        elif g2_g3_corr > 0.5:
            print("\n   📊 Correlación moderada: G2 tiene influencia en G3")
        else:
            print("\n   ⚠️ Correlación baja: G2 no es un predictor fuerte de G3")
        
        return correlation
    else:
        print("⚠️ No se encontraron las columnas G1, G2, G3")
        return None


if __name__ == "__main__":
    # Ejecutar el procesamiento
    results = process_student()
    
    # Mostrar primeros registros procesados
    print("\n📋 Primeros 5 registros procesados (características):")
    print(results['X_train'].head())
    
    print("\n📋 Primeros 5 valores objetivo (G3):")
    print(results['y_train'].head())
    
    print("\n📊 Dimensiones:")
    print(f"   • X_train: {results['X_train'].shape}")
    print(f"   • X_test: {results['X_test'].shape}")
    print(f"   • y_train: {results['y_train'].shape}")
    print(f"   • y_test: {results['y_test'].shape}")
    
    # Análisis de correlación
    print("\n")
    analyze_grade_correlation(results)