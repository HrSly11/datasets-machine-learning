"""
Vista Titanic - Interfaz para el ejercicio del dataset Titanic
VERSIÓN SIN DUPLICADOS
"""
import streamlit as st
import sys
from pathlib import Path

# Agregar el directorio raíz al path para imports
root_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_path))

from ui.components import sidebar, metrics, charts, tables


def render():
    """Renderiza la vista completa del ejercicio Titanic"""
    
    # Título de la página
    st.title("🚢 Dataset Titanic - Predicción de Supervivencia")
    st.markdown("---")
    
    # Descripción del ejercicio
    with st.expander("📋 Descripción del Ejercicio", expanded=False):
        st.markdown("""
        ### Objetivo
        Preparar los datos del Titanic para un modelo que prediga la supervivencia de los pasajeros.
        
        ### Dataset
        El dataset contiene información sobre los pasajeros del Titanic, incluyendo:
        - **Survived**: Variable objetivo (0 = No sobrevivió, 1 = Sobrevivió)
        - **Pclass**: Clase del pasajero (1, 2, 3)
        - **Sex**: Sexo del pasajero
        - **Age**: Edad
        - **SibSp**: Número de hermanos/cónyuges a bordo
        - **Parch**: Número de padres/hijos a bordo
        - **Fare**: Tarifa pagada
        - **Embarked**: Puerto de embarque (C, Q, S)
        
        ### Las 6 Etapas del Procesamiento
        1. ✅ **Carga y Exploración**: Importar datos y análisis inicial
        2. ✅ **Limpieza**: Eliminar columnas irrelevantes, duplicados y nulos
        3. ✅ **Codificación**: Label Encoding para Sex y Embarked
        4. ✅ **Normalización**: Estandarizar Age y Fare
        5. ✅ **División**: Split 70/30 estratificado
        6. ✅ **Resultados**: Métricas y visualización final
        """)
    
    # Sidebar con opciones
    st.sidebar.title("⚙️ Configuración")
    
    # Opciones de procesamiento
    options = sidebar.render_processing_options()
    
    # Botón de ejecución
    execute = sidebar.render_execution_button("🚀 Procesar Dataset Titanic", key="exec_titanic")
    
    # Información del proyecto
    sidebar.render_info()
    
    # ========== 6 TABS PARA LAS 6 ETAPAS ==========
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "1️⃣ Carga y Exploración",
        "2️⃣ Limpieza de Datos",
        "3️⃣ Codificación",
        "4️⃣ Normalización",
        "5️⃣ División Train/Test",
        "6️⃣ Resumen Final"
    ])
    
    # Estado de la aplicación
    if 'titanic_processed' not in st.session_state:
        st.session_state.titanic_processed = False
    
    # Si no se ha ejecutado el procesamiento
    if not execute and not st.session_state.titanic_processed:
        with tab1:
            st.info("👈 Configura las opciones en el sidebar y presiona el botón para comenzar el procesamiento")
        return
    
    # Importar la lógica del ejercicio
    try:
        from core.exercises import titanic
        
        # Ejecutar el procesamiento
        with st.spinner("🔄 Procesando dataset Titanic..."):
            results = titanic.process_titanic(
                test_size=options['test_size'],
                random_state=int(options['random_state'])
            )
        
        st.session_state.titanic_processed = True
        st.success("✅ Procesamiento completado exitosamente")
        
        # ========== TAB 1: CARGA Y EXPLORACIÓN (ETAPAS 1-2) ==========
        with tab1:
            st.markdown("## 📥 ETAPA 1-2: Carga y Exploración Inicial")
            st.markdown("*Importación del dataset y análisis exploratorio de datos*")
            st.markdown("---")
            
            # Métricas del dataset original
            metrics.show_dataset_metrics(results['df_original'], "📊 Métricas Generales")
            
            st.markdown("---")
            
            # Vista previa del dataset
            tables.show_dataframe_preview(results['df_original'], "👀 Vista Previa de Datos", n_rows=10)
            
            st.markdown("---")
            
            # Estadísticas descriptivas (SOLO UNA VEZ)
            st.markdown("### 📈 Estadísticas Descriptivas")
            st.dataframe(results['df_original'].describe(), use_container_width=True)
            
            st.markdown("---")
            
            # Análisis de datos faltantes (SOLO GRÁFICO)
            st.markdown("### ⚠️ Valores Faltantes")
            charts.plot_missing_data(results['df_original'])
            
            st.markdown("---")
            
            # Resumen de variables categóricas
            tables.show_categorical_summary(results['df_original'])
        
        # ========== TAB 2: LIMPIEZA (ETAPA 3) ==========
        with tab2:
            st.markdown("## 🧹 ETAPA 3: Limpieza de Datos")
            st.markdown("*Eliminación de columnas irrelevantes, duplicados y manejo de valores nulos*")
            st.markdown("---")
            
            # Paso 1: Columnas eliminadas
            st.markdown("### 🗑️ Paso 1: Eliminación de Columnas Irrelevantes")
            dropped_cols = set(results['df_original'].columns) - set(results['df_cleaned'].columns)
            
            if dropped_cols:
                st.warning(f"Se eliminaron {len(dropped_cols)} columnas:")
                for col in dropped_cols:
                    st.markdown(f"- ❌ **{col}** - No aporta información útil para el modelo")
            else:
                st.info("No se eliminaron columnas en este paso")
            
            st.markdown("---")
            
            # Paso 2: Duplicados
            st.markdown("### 🔄 Paso 2: Eliminación de Duplicados")
            dup_count = results['df_original'].duplicated().sum()
            
            if dup_count > 0:
                st.warning(f"⚠️ Se encontraron {dup_count} filas duplicadas ({dup_count/len(results['df_original'])*100:.2f}% del total)")
            else:
                st.success("✅ No se encontraron filas duplicadas")
            
            st.markdown("---")
            
            # Paso 3: Manejo de valores nulos
            st.markdown("### 💉 Paso 3: Manejo de Valores Nulos")
            
            st.info("""
            **Estrategia aplicada:**
            - **Age**: Rellenado con la **media** (valor numérico central)
            - **Embarked**: Rellenado con la **moda** (valor más frecuente)
            - **Fare**: Rellenado con la **mediana** (resistente a outliers)
            """)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📊 Antes de la Limpieza")
                missing_before = results['df_original'].isnull().sum()
                missing_before = missing_before[missing_before > 0]
                if len(missing_before) > 0:
                    for col, count in missing_before.items():
                        st.metric(col, f"{count} nulos", delta=f"{count/len(results['df_original'])*100:.1f}%", delta_color="inverse")
                else:
                    st.success("✅ Sin valores nulos")
            
            with col2:
                st.markdown("#### ✅ Después de la Limpieza")
                missing_after = results['df_cleaned'].isnull().sum()
                missing_after = missing_after[missing_after > 0]
                if len(missing_after) > 0:
                    for col, count in missing_after.items():
                        st.metric(col, f"{count} nulos")
                else:
                    st.success("✅ Sin valores nulos - Limpieza exitosa")
            
            st.markdown("---")
            
            # Comparación antes/después
            tables.show_comparison_table(results['df_original'], results['df_cleaned'], "Original", "Limpio")
        
        # ========== TAB 3: CODIFICACIÓN (ETAPA 4) ==========
        with tab3:
            st.markdown("## 🔢 ETAPA 4: Codificación de Variables Categóricas")
            st.markdown("*Transformación de variables categóricas a numéricas usando Label Encoding*")
            st.markdown("---")
            
            st.info("""
            **Label Encoding** asigna un número entero a cada categoría:
            - **Sex**: male=1, female=0
            - **Embarked**: S=2, C=1, Q=0
            """)
            
            # Resumen de codificación
            if 'df_encoded' in results:
                st.markdown("### 🔄 Resumen de Codificación")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### ➕ Variables Originales")
                    cat_cols = ['Sex', 'Embarked']
                    available_cols = [col for col in cat_cols if col in results['df_cleaned'].columns]
                    if available_cols:
                        st.dataframe(results['df_cleaned'][available_cols].head(10), use_container_width=True)
                        for col in available_cols:
                            st.caption(f"{col}: `{results['df_cleaned'][col].dtype}` (categórico)")
                
                with col2:
                    st.markdown("#### 🔢 Variables Codificadas")
                    if available_cols:
                        st.dataframe(results['df_encoded'][available_cols].head(10), use_container_width=True)
                        for col in available_cols:
                            st.caption(f"{col}: `{results['df_encoded'][col].dtype}` (numérico)")
                
                st.markdown("---")
                
                # Vista previa completa
                tables.show_dataframe_preview(results['df_encoded'], "👀 Dataset Completo Codificado", n_rows=5)
        
        # ========== TAB 4: NORMALIZACIÓN (ETAPA 5) ==========
        with tab4:
            st.markdown("## 📏 ETAPA 5: Normalización de Variables Numéricas")
            st.markdown("*Estandarización usando StandardScaler (media=0, desviación estándar=1)*")
            st.markdown("---")
            
            st.info("""
            **StandardScaler** transforma las variables para que tengan:
            - **Media (μ) = 0**
            - **Desviación estándar (σ) = 1**
            
            **Fórmula:** `z = (x - μ) / σ`
            
            **Variables estandarizadas:** Age, Fare
            """)
            
            if 'df_normalized' in results:
                st.markdown("---")
                
                # Comparación estadística
                st.markdown("### 📊 Comparación de Estadísticas")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### 📈 Antes de Normalizar")
                    numeric_cols = ['Age', 'Fare']
                    available_numeric = [col for col in numeric_cols if col in results['df_encoded'].columns]
                    if available_numeric:
                        st.dataframe(
                            results['df_encoded'][available_numeric].describe(),
                            use_container_width=True
                        )
                
                with col2:
                    st.markdown("#### ✅ Después de Normalizar")
                    if available_numeric:
                        st.dataframe(
                            results['df_normalized'][available_numeric].describe(),
                            use_container_width=True
                        )
                
                st.success("✅ Observa cómo la media se aproxima a 0 y la desviación estándar a 1")
                
                st.markdown("---")
                
                # Comparación visual
                st.markdown("### 📉 Comparación Visual de Distribuciones")
                
                if available_numeric:
                    selected_col = st.selectbox(
                        "Selecciona una variable para comparar:",
                        available_numeric,
                        key="norm_compare"
                    )
                    
                    if selected_col:
                        charts.plot_before_after_comparison(
                            results['df_encoded'],
                            results['df_normalized'],
                            selected_col
                        )
        
        # ========== TAB 5: DIVISIÓN (ETAPA 6) ==========
        with tab5:
            st.markdown("## ✂️ ETAPA 6: División en Conjuntos de Entrenamiento y Prueba")
            st.markdown("*Separación de datos para entrenar y evaluar modelos de Machine Learning*")
            st.markdown("---")
            
            st.info(f"""
            **Configuración de la división:**
            - **Entrenamiento:** {(1-options['test_size'])*100:.0f}% de los datos
            - **Prueba:** {options['test_size']*100:.0f}% de los datos
            - **Estratificación:** Activada (mantiene proporción de supervivientes)
            - **Random State:** {int(options['random_state'])} (para reproducibilidad)
            """)
            
            # Métricas de división
            metrics.show_split_metrics(
                results['X_train'],
                results['X_test'],
                results['y_train'],
                results['y_test']
            )
            
            st.markdown("---")
            
            # Vista previa de conjuntos
            st.markdown("### 👀 Vista Previa de los Conjuntos")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 🏋️ Conjunto de Entrenamiento")
                st.dataframe(results['X_train'].head(5), use_container_width=True)
                st.caption(f"Shape: {results['X_train'].shape}")
            
            with col2:
                st.markdown("#### 🧪 Conjunto de Prueba")
                st.dataframe(results['X_test'].head(5), use_container_width=True)
                st.caption(f"Shape: {results['X_test'].shape}")
            
            st.markdown("---")
            
            # Visualización de distribución
            st.markdown("### 📊 Distribución de Supervivencia")
            
            col1, col2 = st.columns(2)
            
            with col1:
                charts.plot_categorical_distribution(
                    results['y_train'].to_frame(name='Survived'),
                    'Survived'
                )
            
            with col2:
                charts.plot_categorical_distribution(
                    results['y_test'].to_frame(name='Survived'),
                    'Survived'
                )
        
        # ========== TAB 6: RESUMEN FINAL ==========
        with tab6:
            st.markdown("## 🎉 Resumen Final del Procesamiento")
            st.markdown("*Visualización completa del flujo de preprocesamiento de datos*")
            st.markdown("---")
            
            # Resumen del procesamiento
            metrics.show_processing_summary(results['df_original'], results['df_normalized'])
            
            st.markdown("---")
            
            # Checklist de etapas completadas
            st.markdown("### ✅ Checklist de Etapas Completadas")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.success("✅ **Etapa 1:** Carga del dataset")
                st.success("✅ **Etapa 2:** Exploración inicial")
                st.success("✅ **Etapa 3:** Limpieza de datos")
            
            with col2:
                st.success("✅ **Etapa 4:** Codificación de variables")
                st.success("✅ **Etapa 5:** Normalización/Estandarización")
                st.success("✅ **Etapa 6:** División train/test")
            
            st.markdown("---")
            
            # Métricas finales
            st.markdown("### 🎯 Métricas Finales")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Total Procesado",
                    f"{len(results['df_normalized'])} registros"
                )
            
            with col2:
                st.metric(
                    "Características",
                    f"{results['X_train'].shape[1]} features"
                )
            
            with col3:
                st.metric(
                    "Set Entrenamiento",
                    f"{len(results['X_train'])} muestras"
                )
            
            with col4:
                st.metric(
                    "Set Prueba",
                    f"{len(results['X_test'])} muestras"
                )
            
            st.markdown("---")
            
            # Botón de descarga
            st.markdown("### 💾 Descargar Datos Procesados")
            
            import pandas as pd
            final_df = pd.concat([results['X_train'], results['y_train']], axis=1)
            sidebar.render_download_button(final_df, "titanic_processed.csv", "📥 Descargar Conjunto de Entrenamiento")
            
            st.markdown("---")
            
            # Mensaje final
            st.success("""
            🎉 **¡Procesamiento completado exitosamente!**
            
            Los datos del Titanic han sido procesados siguiendo las 6 etapas del preprocesamiento
            y están listos para ser utilizados en algoritmos de Machine Learning.
            """)
    
    except Exception as e:
        st.error(f"❌ Error durante el procesamiento: {str(e)}")
        st.exception(e)