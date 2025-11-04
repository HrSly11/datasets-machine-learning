"""
Vista Iris - Interfaz para el ejercicio del dataset Iris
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
    """Renderiza la vista completa del ejercicio Iris"""
    
    # Título de la página
    st.title("🌸 Dataset Iris - Clasificación de Especies")
    st.markdown("---")
    
    # Descripción del ejercicio
    with st.expander("📋 Descripción del Ejercicio", expanded=False):
        st.markdown("""
        ### Objetivo
        Implementar un flujo completo de preprocesamiento y visualizar resultados.
        
        ### Dataset
        Dataset clásico de clasificación de flores Iris con:
        - **sepal length (cm)**: Longitud del sépalo
        - **sepal width (cm)**: Ancho del sépalo
        - **petal length (cm)**: Longitud del pétalo
        - **petal width (cm)**: Ancho del pétalo
        - **target**: Especie (0=Setosa, 1=Versicolor, 2=Virginica)
        
        ### Características
        - 150 muestras (50 por cada especie)
        - 4 características numéricas
        - 3 clases balanceadas
        - Sin valores faltantes
        
        ### Las 6 Etapas del Procesamiento
        1. ✅ **Carga y Exploración**: Cargar desde sklearn.datasets
        2. ✅ **Limpieza**: Verificar calidad de datos
        3. ✅ **Codificación**: No necesaria (todo numérico)
        4. ✅ **Normalización**: StandardScaler
        5. ✅ **División**: Split 70/30 estratificado
        6. ✅ **Resultados**: Visualizaciones y métricas
        """)
    
    # Sidebar con opciones
    st.sidebar.title("⚙️ Configuración")
    
    # Opciones de procesamiento
    options = sidebar.render_processing_options()
    
    # Botón de ejecución
    execute = sidebar.render_execution_button("🚀 Procesar Dataset Iris", key="exec_iris")
    
    # Información del proyecto
    sidebar.render_info()
    
    # ========== 6 TABS PARA LAS 6 ETAPAS ==========
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "1️⃣ Carga y Exploración",
        "2️⃣ Verificación de Datos",
        "3️⃣ Codificación",
        "4️⃣ Estandarización",
        "5️⃣ División Train/Test",
        "6️⃣ Visualizaciones"
    ])
    
    # Estado de la aplicación
    if 'iris_processed' not in st.session_state:
        st.session_state.iris_processed = False
    
    # Si no se ha ejecutado el procesamiento
    if not execute and not st.session_state.iris_processed:
        with tab1:
            st.info("👈 Configura las opciones en el sidebar y presiona el botón para comenzar el procesamiento")
        return
    
    # Importar la lógica del ejercicio
    try:
        from core.exercises import iris
        
        # Ejecutar el procesamiento
        with st.spinner("🔄 Procesando dataset Iris..."):
            results = iris.process_iris(
                test_size=options['test_size'],
                random_state=int(options['random_state'])
            )
        
        st.session_state.iris_processed = True
        st.success("✅ Procesamiento completado exitosamente")
        
        # ========== TAB 1: CARGA Y EXPLORACIÓN (ETAPAS 1-2) ==========
        with tab1:
            st.markdown("## 📥 ETAPA 1-2: Carga desde sklearn y Exploración")
            st.markdown("*Dataset cargado directamente desde sklearn.datasets.load_iris()*")
            st.markdown("---")
            
            st.info("""
            🌸 **Dataset Iris (Ronald Fisher, 1936)**
            
            Uno de los datasets más famosos en Machine Learning, usado para:
            clasificación multiclase, análisis de patrones, y evaluación de algoritmos.
            """)
            
            # Métricas del dataset
            metrics.show_dataset_metrics(results['df_original'], "📊 Métricas Generales")
            
            st.markdown("---")
            
            # Vista previa
            tables.show_dataframe_preview(results['df_original'], "👀 Vista Previa de Datos", n_rows=10)
            
            st.markdown("---")
            
            # Información de las especies
            st.markdown("### 🌸 Distribución de Especies")
            
            species_names = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}
            target_df = results['df_original'].copy()
            target_df['species'] = target_df['target'].map(species_names)
            
            col1, col2, col3 = st.columns(3)
            
            for idx, (col, species) in enumerate(zip([col1, col2, col3], species_names.values())):
                with col:
                    count = (target_df['target'] == idx).sum()
                    st.metric(
                        f"🌸 {species}",
                        f"{count} muestras",
                        f"{count/len(target_df)*100:.1f}%"
                    )
            
            st.success("✅ Dataset perfectamente balanceado: 50 muestras por cada especie")
            
            st.markdown("---")
            
            # Estadísticas descriptivas
            st.markdown("### 📈 Estadísticas Descriptivas")
            st.dataframe(results['df_original'].drop('target', axis=1).describe(), use_container_width=True)
        
        # ========== TAB 2: VERIFICACIÓN (ETAPA 3) ==========
        with tab2:
            st.markdown("## 🧹 ETAPA 3: Verificación de Calidad de Datos")
            st.markdown("*El dataset Iris es limpio por defecto, pero verificamos su calidad*")
            st.markdown("---")
            
            st.success("""
            ✅ **El dataset Iris es uno de los más limpios en ML** porque fue cuidadosamente
            curado por Ronald Fisher y se usa específicamente para enseñanza.
            """)
            
            st.markdown("---")
            
            # Verificación de valores nulos y duplicados
            st.markdown("### 💉 Verificación de Integridad")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                null_count = results['df_original'].isnull().sum().sum()
                st.metric("Valores Nulos", null_count)
                if null_count == 0:
                    st.success("✅ Perfecto")
            
            with col2:
                dup_count = results['df_original'].duplicated().sum()
                st.metric("Duplicados", dup_count)
                if dup_count == 0:
                    st.success("✅ Perfecto")
            
            with col3:
                st.metric("Registros", len(results['df_original']))
            
            with col4:
                st.metric("Características", len(results['df_original'].columns) - 1)
            
            st.markdown("---")
            
            # Detección de outliers
            st.markdown("### 🎯 Análisis de Outliers (Boxplots)")
            
            feature_cols = [col for col in results['df_original'].columns if col != 'target']
            charts.plot_boxplot(results['df_original'], feature_cols)
            
            st.info("Algunos outliers son visibles pero son valores válidos, no errores de medición.")
        
        # ========== TAB 3: CODIFICACIÓN (ETAPA 4) ==========
        with tab3:
            st.markdown("## 🔢 ETAPA 4: Codificación de Variables")
            st.markdown("*Análisis de la necesidad de codificación*")
            st.markdown("---")
            
            st.success("""
            ✅ **No se requiere codificación**
            
            El dataset Iris ya tiene todas sus variables en formato numérico:
            - Las 4 características son medidas en centímetros (float)
            - La variable target es numérica (0, 1, 2)
            - No hay variables categóricas de texto
            """)
            
            st.markdown("---")
            
            # Análisis de tipos de datos
            st.markdown("### 🏷️ Tipos de Datos")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📊 Resumen de Tipos")
                numeric_count = len(results['df_original'].select_dtypes(include=['float64', 'int64']).columns)
                categorical_count = len(results['df_original'].select_dtypes(include=['object', 'category']).columns)
                
                st.metric("Variables Numéricas", numeric_count)
                st.metric("Variables Categóricas", categorical_count)
                
                if categorical_count == 0:
                    st.success("✅ Todas numéricas")
            
            with col2:
                st.markdown("#### 🎯 Variable Target")
                st.info("""
                **Codificación de especies:**
                - 0 = Setosa
                - 1 = Versicolor
                - 2 = Virginica
                
                Ya viene codificada en el dataset.
                """)
        
        # ========== TAB 4: ESTANDARIZACIÓN (ETAPA 5) ==========
        with tab4:
            st.markdown("## 📏 ETAPA 5: Estandarización con StandardScaler")
            st.markdown("*Transformación a media=0 y desviación estándar=1*")
            st.markdown("---")
            
            st.info("""
            **StandardScaler** es ideal para Iris porque:
            - Las características tienen diferentes escalas
            - Los algoritmos ML (KNN, SVM) son sensibles a la escala
            
            **Fórmula:** `z = (x - μ) / σ`
            """)
            
            st.markdown("---")
            
            # Comparación de estadísticas
            st.markdown("### 📊 Comparación de Estadísticas")
            
            col1, col2 = st.columns(2)
            
            feature_cols = [col for col in results['df_original'].columns if col != 'target']
            
            with col1:
                st.markdown("#### 📈 Datos Originales")
                st.dataframe(
                    results['df_original'][feature_cols].describe(),
                    use_container_width=True
                )
                st.caption("Nota: Medias y desviaciones varían")
            
            with col2:
                st.markdown("#### ✅ Datos Estandarizados")
                st.dataframe(
                    results['df_standardized'][feature_cols].describe(),
                    use_container_width=True
                )
                st.caption("Nota: Media ≈ 0 y Std ≈ 1")
            
            st.markdown("---")
            
            # Comparación visual
            st.markdown("### 📉 Comparación Visual")
            
            selected_feature = st.selectbox(
                "Selecciona una característica:",
                feature_cols,
                key="std_compare_iris"
            )
            
            if selected_feature:
                charts.plot_before_after_comparison(
                    results['df_original'],
                    results['df_standardized'],
                    selected_feature
                )
        
        # ========== TAB 5: DIVISIÓN (ETAPA 6) ==========
        with tab5:
            st.markdown("## ✂️ ETAPA 6: División en Conjuntos de Entrenamiento y Prueba")
            st.markdown("*Split 70/30 con estratificación por especies*")
            st.markdown("---")
            
            st.info(f"""
            **Configuración:**
            - **Entrenamiento:** {(1-options['test_size'])*100:.0f}% ({len(results['X_train'])} muestras)
            - **Prueba:** {options['test_size']*100:.0f}% ({len(results['X_test'])} muestras)
            - **Estratificación:** ✅ Activada
            - **Random State:** {int(options['random_state'])}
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
            st.markdown("### 👀 Vista Previa")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 🏋️ Entrenamiento")
                st.dataframe(results['X_train'].head(5), use_container_width=True)
                st.caption(f"Shape: {results['X_train'].shape}")
            
            with col2:
                st.markdown("#### 🧪 Prueba")
                st.dataframe(results['X_test'].head(5), use_container_width=True)
                st.caption(f"Shape: {results['X_test'].shape}")
            
            st.markdown("---")
            
            # Distribución de especies
            st.markdown("### 🌸 Distribución de Especies")
            
            species_names = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}
            
            col1, col2 = st.columns(2)
            
            with col1:
                y_train_df = results['y_train'].to_frame(name='target')
                y_train_df['species'] = y_train_df['target'].map(species_names)
                charts.plot_categorical_distribution(y_train_df, 'species')
            
            with col2:
                y_test_df = results['y_test'].to_frame(name='target')
                y_test_df['species'] = y_test_df['target'].map(species_names)
                charts.plot_categorical_distribution(y_test_df, 'species')
            
            st.success("✅ La estratificación mantiene proporciones similares")
        
        # ========== TAB 6: VISUALIZACIONES (REQUERIDO) ==========
        with tab6:
            st.markdown("## 📊 ETAPA 6: Visualizaciones y Resultados Finales")
            st.markdown("*Gráficos requeridos y análisis completo*")
            st.markdown("---")
            
            # GRÁFICO REQUERIDO
            st.markdown("### 🎯 Gráfico Requerido: Sepal Length vs Petal Length")
            
            st.info("""
            📋 **Requisito del ejercicio:**
            Graficar la distribución de dos características (sepal length vs petal length) 
            diferenciadas por clase (target).
            """)
            
            # Preparar datos
            viz_df = results['df_standardized'].copy()
            viz_df['target'] = results['df_original']['target']
            species_names = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}
            viz_df['species'] = viz_df['target'].map(species_names)
            
            charts.plot_scatter(
                viz_df,
                'sepal length (cm)',
                'petal length (cm)',
                hue_col='species'
            )
            
            st.success("""
            ✅ **Observaciones:**
            - **Setosa** es claramente separable
            - **Versicolor** y **Virginica** tienen cierto solapamiento
            - Ideal para clasificación
            """)
            
            st.markdown("---")
            
            # Exploración adicional
            st.markdown("### 📈 Exploración Adicional")
            
            feature_cols = [col for col in viz_df.columns if col not in ['target', 'species']]
            
            col1, col2 = st.columns(2)
            
            with col1:
                feature_x = st.selectbox("Eje X:", feature_cols, index=0, key="viz_x")
            
            with col2:
                feature_y = st.selectbox("Eje Y:", feature_cols, index=2, key="viz_y")
            
            if feature_x != feature_y:
                charts.plot_scatter(viz_df, feature_x, feature_y, hue_col='species')
            
            st.markdown("---")
            
            # Matriz de correlación
            st.markdown("### 🔥 Matriz de Correlación")
            
            charts.plot_correlation_matrix(results['df_standardized'])
            
            st.markdown("---")
            
            # Resumen final
            st.markdown("### 🎉 Resumen Final")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Muestras", len(results['df_original']))
            
            with col2:
                st.metric("Características", 4)
            
            with col3:
                st.metric("Train Set", len(results['X_train']))
            
            with col4:
                st.metric("Test Set", len(results['X_test']))
            
            st.markdown("---")
            
            # Botón de descarga
            st.markdown("### 💾 Descargar Datos")
            
            import pandas as pd
            final_df = results['X_train'].copy()
            final_df['target'] = results['y_train']
            sidebar.render_download_button(final_df, "iris_processed.csv", "📥 Descargar Entrenamiento")
            
            st.markdown("---")
            
            st.success("""
            🎉 **¡Procesamiento completado!**
            
            El dataset Iris ha sido procesado siguiendo las 6 etapas del preprocesamiento
            y está listo para entrenar algoritmos de clasificación.
            """)
    
    except Exception as e:
        st.error(f"❌ Error durante el procesamiento: {str(e)}")
        st.exception(e)
