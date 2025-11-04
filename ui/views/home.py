"""
Vista Home - Página principal de la aplicación
"""
import streamlit as st


def render():
    """Renderiza la página principal"""
    
    # Header
    st.title("🤖 Procesamiento de Datasets en Machine Learning")
    st.markdown("---")
    
    # Introducción
    st.markdown("""
    ### 👋 Bienvenido
    
    Esta aplicación implementa un flujo completo de **preprocesamiento de datos** 
    para Machine Learning, aplicado a tres datasets clásicos.
    
    """)
    
    # Etapas del procesamiento
    st.markdown("### 🪜 Etapas del Procesamiento")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **1. 📥 Carga del Dataset**
        - Importación de datos desde archivos CSV
        - Conversión a DataFrames de pandas
        
        **2. 🔍 Exploración Inicial**
        - Análisis de estructura (filas, columnas)
        - Identificación de tipos de datos
        - Detección de valores nulos
        
        **3. 🧹 Limpieza de Datos**
        - Eliminación de duplicados
        - Manejo de valores faltantes
        - Tratamiento de outliers
        """)
    
    with col2:
        st.markdown("""
        **4. 🔢 Codificación de Variables**
        - Label Encoding para variables ordinales
        - One-Hot Encoding para variables nominales
        
        **5. 📏 Normalización/Estandarización**
        - StandardScaler para distribuciones normales
        - MinMaxScaler para rangos específicos
        
        **6. ✂️ División de Datos**
        - Separación en conjuntos de entrenamiento y prueba
        - Estratificación cuando sea necesario
        """)
    
    st.markdown("---")
    
    # Datasets disponibles
    st.markdown("### 📊 Datasets Disponibles")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        #### 🚢 Titanic
        
        **Objetivo:** Predecir supervivencia
        
        - 891 pasajeros
        - Variables demográficas
        - Variables de embarque
        - Análisis de características
        
        """)
        if st.button("Ver Titanic →", key="btn_titanic", use_container_width=True):
            st.switch_page("pages/1_Titanic.py")
    
    with col2:
        st.markdown("""
        #### 📚 Student Performance
        
        **Objetivo:** Predecir nota final
        
        - Datos de estudiantes
        - Variables socioeconómicas
        - Hábitos de estudio
        - Correlación de notas
        
        """)
        if st.button("Ver Student →", key="btn_student", use_container_width=True):
            st.switch_page("pages/2_Student.py")
    
    with col3:
        st.markdown("""
        #### 🌸 Iris
        
        **Objetivo:** Clasificar especies
        
        - 150 flores
        - 4 características físicas
        - 3 especies de iris
        - Dataset balanceado
        
        """)
        if st.button("Ver Iris →", key="btn_iris", use_container_width=True):
            st.switch_page("pages/3_Iris.py")
    
    st.markdown("---")
    
    # Tecnologías utilizadas
    st.markdown("### 🛠️ Tecnologías Utilizadas")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **Procesamiento de Datos**
        - 🐼 Pandas
        - 🔢 NumPy
        - 📊 Scikit-learn
        """)
    
    with col2:
        st.markdown("""
        **Visualización**
        - 📈 Matplotlib
        - 🎨 Seaborn
        - 📉 Plotly (opcional)
        """)
    
    with col3:
        st.markdown("""
        **Interfaz**
        - 🎯 Streamlit
        - 🎨 Custom CSS
        - 📱 Responsive Design
        """)
    
    st.markdown("---")
    
    # Instrucciones de uso
    with st.expander("📖 Cómo usar esta aplicación"):
        st.markdown("""
        1. **Selecciona un dataset** desde el menú lateral o usando los botones de arriba
        2. **Configura las opciones** de procesamiento en el sidebar
        3. **Ejecuta el procesamiento** haciendo clic en el botón principal
        4. **Explora los resultados**:
           - Métricas y estadísticas
           - Visualizaciones interactivas
           - Tablas de datos procesados
        5. **Descarga los datos** procesados si lo deseas
        
        💡 **Tip:** Cada dataset tiene características únicas que requieren 
        diferentes técnicas de preprocesamiento.
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Desarrollado con ❤️ usando Python y Streamlit</p>
        <p>Procesamiento de Datos para Machine Learning - 2025</p>
    </div>
    """, unsafe_allow_html=True)
