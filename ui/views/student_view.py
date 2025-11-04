"""
Vista Student - Interfaz para el ejercicio del dataset Student Performance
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
    """Renderiza la vista completa del ejercicio Student Performance"""
    
    # Título de la página
    st.title("📚 Dataset Student Performance - Predicción de Notas")
    st.markdown("---")
    
    # Descripción del ejercicio
    with st.expander("📋 Descripción del Ejercicio", expanded=False):
        st.markdown("""
        ### Objetivo
        Procesar los datos de estudiantes para predecir la nota final (G3).
        
        ### Dataset
        Contiene información sobre el rendimiento académico de estudiantes, incluyendo:
        - **G1, G2**: Notas del primer y segundo periodo
        - **G3**: Nota final (variable objetivo)
        - **school**: Escuela (GP o MS)
        - **sex**: Sexo del estudiante
        - **age**: Edad
        - **address**: Tipo de dirección (urbana o rural)
        - **studytime**: Tiempo de estudio semanal
        - **failures**: Número de fallos previos
        - **absences**: Número de ausencias
        
        ### Las 6 Etapas del Procesamiento
        1. ✅ **Carga y Exploración**: Importar datos y análisis inicial
        2. ✅ **Limpieza**: Eliminar duplicados y valores inconsistentes
        3. ✅ **Codificación**: One-Hot Encoding de variables categóricas
        4. ✅ **Normalización**: MinMax Scaling (0-1)
        5. ✅ **División**: Split 80/20
        6. ✅ **Resultados**: Análisis de correlación G1-G2-G3
        """)
    
    # Sidebar con opciones
    st.sidebar.title("⚙️ Configuración")
    
    # Opciones de procesamiento (modificadas para 80/20)
    st.sidebar.markdown("### ⚙️ Opciones de Procesamiento")
    
    options = {
        'test_size': st.sidebar.slider(
            "Tamaño del conjunto de prueba (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            help="Porcentaje de datos reservados para testing"
        ) / 100,
        
        'random_state': st.sidebar.number_input(
            "Random State",
            min_value=0,
            max_value=999,
            value=42,
            help="Semilla para reproducibilidad"
        )
    }
    
    # Botón de ejecución
    execute = sidebar.render_execution_button("🚀 Procesar Dataset Student", key="exec_student")
    
    # Información del proyecto
    sidebar.render_info()
    
    # ========== 6 TABS PARA LAS 6 ETAPAS ==========
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "1️⃣ Carga y Exploración",
        "2️⃣ Limpieza de Datos",
        "3️⃣ Codificación",
        "4️⃣ Normalización",
        "5️⃣ División Train/Test",
        "6️⃣ Análisis de Correlación"
    ])
    
    # Estado de la aplicación
    if 'student_processed' not in st.session_state:
        st.session_state.student_processed = False
    
    # Si no se ha ejecutado el procesamiento
    if not execute and not st.session_state.student_processed:
        with tab1:
            st.info("👈 Configura las opciones en el sidebar y presiona el botón para comenzar el procesamiento")
        return
    
    # Importar la lógica del ejercicio
    try:
        from core.exercises import student
        
        # Ejecutar el procesamiento
        with st.spinner("🔄 Procesando dataset Student Performance..."):
            results = student.process_student(
                test_size=options['test_size'],
                random_state=int(options['random_state'])
            )
        
        st.session_state.student_processed = True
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
            
            # Resumen categórico
            tables.show_categorical_summary(results['df_original'])
            
            st.markdown("---")
            
            # Distribución de la variable objetivo
            st.markdown("### 🎯 Distribución de Notas Finales (G3)")
            charts.plot_distribution(results['df_original'], 'G3', bins=20)
        
        # ========== TAB 2: LIMPIEZA (ETAPA 3) ==========
        with tab2:
            st.markdown("## 🧹 ETAPA 3: Limpieza de Datos")
            st.markdown("*Eliminación de duplicados y valores inconsistentes*")
            st.markdown("---")
            
            # Paso 1: Duplicados
            st.markdown("### 🔄 Paso 1: Eliminación de Duplicados")
            dup_count = results['df_original'].duplicated().sum()
            
            if dup_count > 0:
                st.warning(f"⚠️ Se encontraron {dup_count} filas duplicadas ({dup_count/len(results['df_original'])*100:.2f}% del total)")
            else:
                st.success("✅ No se encontraron filas duplicadas")
            
            st.markdown("---")
            
            # Paso 2: Valores nulos
            st.markdown("### 💉 Paso 2: Verificación de Valores Nulos")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📊 Dataset Original")
                null_count = results['df_original'].isnull().sum().sum()
                st.metric("Total de Valores Nulos", null_count)
                if null_count == 0:
                    st.success("✅ No hay valores nulos")
            
            with col2:
                st.markdown("#### ✅ Dataset Limpio")
                null_count_clean = results['df_cleaned'].isnull().sum().sum()
                st.metric("Total de Valores Nulos", null_count_clean)
                if null_count_clean == 0:
                    st.success("✅ Limpieza exitosa")
            
            st.markdown("---")
            
            # Paso 3: Valores inconsistentes
            st.markdown("### 🎯 Paso 3: Validación de Rangos de Notas")
            
            st.info("""
            **Validación realizada:**
            - Verificar que G1, G2, G3 estén en el rango válido [0-20]
            - Eliminar registros con valores fuera de rango
            - Asegurar coherencia en los datos
            """)
            
            # Verificar que las notas estén en rango
            valid_g1 = ((results['df_cleaned']['G1'] >= 0) & (results['df_cleaned']['G1'] <= 20)).all()
            valid_g2 = ((results['df_cleaned']['G2'] >= 0) & (results['df_cleaned']['G2'] <= 20)).all()
            valid_g3 = ((results['df_cleaned']['G3'] >= 0) & (results['df_cleaned']['G3'] <= 20)).all()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if valid_g1:
                    st.success("✅ **G1** en rango [0-20]")
                else:
                    st.error("❌ **G1** fuera de rango")
            
            with col2:
                if valid_g2:
                    st.success("✅ **G2** en rango [0-20]")
                else:
                    st.error("❌ **G2** fuera de rango")
            
            with col3:
                if valid_g3:
                    st.success("✅ **G3** en rango [0-20]")
                else:
                    st.error("❌ **G3** fuera de rango")
            
            st.markdown("---")
            
            # Comparación antes/después
            tables.show_comparison_table(results['df_original'], results['df_cleaned'], "Original", "Limpio")
        
        # ========== TAB 3: CODIFICACIÓN (ETAPA 4) ==========
        with tab3:
            st.markdown("## 🔢 ETAPA 4: Codificación de Variables Categóricas")
            st.markdown("*Transformación usando One-Hot Encoding*")
            st.markdown("---")
            
            st.info("""
            **One-Hot Encoding** crea columnas binarias (0 o 1) para cada categoría:
            - Cada valor único se convierte en una nueva columna
            - Se usa `drop_first=True` para evitar multicolinealidad
            - Ideal para variables nominales sin orden
            
            **Ejemplo:** 
            - `school` → `school_GP`, `school_MS`
            - `sex` → `sex_M`, `sex_F`
            """)
            
            st.markdown("---")
            
            # Comparación antes/después
            st.markdown("### 📊 Comparación: Antes vs Después")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📝 Datos Originales")
                st.metric("Columnas Totales", len(results['df_cleaned'].columns))
                categorical_cols = results['df_cleaned'].select_dtypes(include=['object']).columns.tolist()
                st.metric("Variables Categóricas", len(categorical_cols))
                
                tables.show_dataframe_preview(results['df_cleaned'], n_rows=5)
            
            with col2:
                st.markdown("#### 🎯 Datos Codificados")
                st.metric("Columnas Totales", len(results['df_encoded'].columns))
                st.metric("Variables Categóricas", 0)
                st.success("✅ Todas las variables son numéricas")
                
                tables.show_dataframe_preview(results['df_encoded'], n_rows=5)
            
            st.markdown("---")
            
            st.success(f"""
            ✅ **Transformación completada:**
            - Columnas originales: {len(results['df_cleaned'].columns)}
            - Columnas después de encoding: {len(results['df_encoded'].columns)}
            - Columnas añadidas: {len(results['df_encoded'].columns) - len(results['df_cleaned'].columns)}
            """)
        
        # ========== TAB 4: NORMALIZACIÓN (ETAPA 5) ==========
        with tab4:
            st.markdown("## 📏 ETAPA 5: Normalización de Variables Numéricas")
            st.markdown("*Escalado a rango [0, 1] usando MinMaxScaler*")
            st.markdown("---")
            
            st.info("""
            **MinMaxScaler** transforma las variables al rango [0, 1]:
            - **Fórmula:** `x_scaled = (x - x_min) / (x_max - x_min)`
            - **Resultado:** Todos los valores quedan entre 0 y 1
            - **Ventaja:** Mantiene la forma de la distribución original
            
            **Variables normalizadas:** age, absences, G1, G2, y todas las columnas one-hot
            """)
            
            st.markdown("---")
            
            # Comparación estadística
            st.markdown("### 📊 Comparación de Estadísticas")
            
            col1, col2 = st.columns(2)
            
            # Seleccionar algunas columnas para mostrar
            sample_cols = [col for col in ['age', 'absences', 'G1', 'G2'] if col in results['df_encoded'].columns][:4]
            
            with col1:
                st.markdown("#### 📈 Antes de Normalizar")
                if sample_cols:
                    st.dataframe(
                        results['df_encoded'][sample_cols].describe(),
                        use_container_width=True
                    )
            
            with col2:
                st.markdown("#### ✅ Después de Normalizar")
                if sample_cols:
                    st.dataframe(
                        results['df_normalized'][sample_cols].describe(),
                        use_container_width=True
                    )
            
            st.success("✅ Todos los valores ahora están entre 0 y 1 (min=0, max=1)")
            
            st.markdown("---")
            
            # Comparación visual
            st.markdown("### 📉 Comparación Visual")
            
            if sample_cols:
                selected_col = st.selectbox(
                    "Selecciona una variable para comparar:",
                    sample_cols,
                    key="norm_compare_student"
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
            st.markdown("*Separación 80/20 para entrenar y evaluar modelos*")
            st.markdown("---")
            
            st.info(f"""
            **Configuración de la división:**
            - **Entrenamiento:** {(1-options['test_size'])*100:.0f}% ({len(results['X_train'])} muestras)
            - **Prueba:** {options['test_size']*100:.0f}% ({len(results['X_test'])} muestras)
            - **Estratificación:** No aplicada (G3 es variable continua)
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
            st.markdown("### 👀 Vista Previa de los Conjuntos")
            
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
            
            # Distribución de notas
            st.markdown("### 📊 Distribución de Notas Finales (G3)")
            
            col1, col2 = st.columns(2)
            
            with col1:
                charts.plot_distribution(results['y_train'].to_frame(name='G3'), 'G3', bins=20)
            
            with col2:
                charts.plot_distribution(results['y_test'].to_frame(name='G3'), 'G3', bins=20)
        
        # ========== TAB 6: ANÁLISIS DE CORRELACIÓN (RETO ADICIONAL) ==========
        with tab6:
            st.markdown("## 📊 RETO ADICIONAL: Análisis de Correlación entre Notas")
            st.markdown("*Análisis de la relación entre G1, G2 y G3*")
            st.markdown("---")
            
            st.info("""
            🎯 **Objetivo del reto:** Analizar la correlación entre las notas G1, G2 y G3.
            
            Esto nos permite entender:
            - ¿Qué tan relacionadas están las notas entre períodos?
            - ¿Son G1 y G2 buenos predictores de G3?
            - ¿Existe una progresión lineal en las notas?
            """)
            
            # Análisis detallado G1, G2, G3
            if all(col in results['df_original'].columns for col in ['G1', 'G2', 'G3']):
                st.markdown("### 📈 Matriz de Correlación G1-G2-G3")
                
                import pandas as pd
                correlation = results['df_original'][['G1', 'G2', 'G3']].corr()
                
                # Mostrar matriz
                st.dataframe(correlation.style.background_gradient(cmap='coolwarm', axis=None), use_container_width=True)
                
                st.markdown("---")
                
                # Interpretación
                st.markdown("### 💡 Interpretación")
                
                g1_g2 = correlation.loc['G1', 'G2']
                g1_g3 = correlation.loc['G1', 'G3']
                g2_g3 = correlation.loc['G2', 'G3']
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Correlación G1-G2", f"{g1_g2:.3f}")
                    if g1_g2 > 0.7:
                        st.success("✅ Alta")
                    elif g1_g2 > 0.4:
                        st.info("📊 Moderada")
                    else:
                        st.warning("⚠️ Baja")
                
                with col2:
                    st.metric("Correlación G1-G3", f"{g1_g3:.3f}")
                    if g1_g3 > 0.7:
                        st.success("✅ Alta")
                    elif g1_g3 > 0.4:
                        st.info("📊 Moderada")
                    else:
                        st.warning("⚠️ Baja")
                
                with col3:
                    st.metric("Correlación G2-G3", f"{g2_g3:.3f}")
                    if g2_g3 > 0.7:
                        st.success("✅ Alta")
                    elif g2_g3 > 0.4:
                        st.info("📊 Moderada")
                    else:
                        st.warning("⚠️ Baja")
                
                st.markdown("---")
                
                # Conclusión
                st.markdown("### 📝 Conclusión")
                
                if g2_g3 > 0.8:
                    st.success(f"""
                    ✅ **Correlación muy alta entre G2 y G3 ({g2_g3:.3f})**
                    - G2 es un excelente predictor de la nota final
                    - Los estudiantes tienden a mantener su rendimiento
                    """)
                elif g2_g3 > 0.5:
                    st.info(f"""
                    📊 **Correlación moderada-alta entre G2 y G3 ({g2_g3:.3f})**
                    - G2 tiene influencia en la nota final
                    - Existe cierta variabilidad en el rendimiento
                    """)
                else:
                    st.warning(f"""
                    ⚠️ **Correlación moderada-baja entre G2 y G3 ({g2_g3:.3f})**
                    - G2 no es un predictor fuerte
                    - Otros factores influyen significativamente
                    """)
                
                st.markdown("---")
                
                # Gráficos de dispersión
                st.markdown("### 📈 Relación Visual entre Notas")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    charts.plot_scatter(results['df_original'], 'G1', 'G3')
                
                with col2:
                    charts.plot_scatter(results['df_original'], 'G2', 'G3')
            
            st.markdown("---")
            
            # Botón de descarga
            st.markdown("### 💾 Descargar Datos Procesados")
            
            import pandas as pd
            final_df = pd.concat([results['X_train'], results['y_train']], axis=1)
            sidebar.render_download_button(final_df, "student_processed.csv", "📥 Descargar Entrenamiento")
    
    except Exception as e:
        st.error(f"❌ Error durante el procesamiento: {str(e)}")
        st.exception(e)