"""
Componente de Sidebar - Configuración y navegación
"""
import streamlit as st


def render_info():
    """Renderiza información general en el sidebar"""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Acerca del Proyecto")
    st.sidebar.info(
        """
        **Procesamiento de Datasets en ML**
        
        Este proyecto implementa las etapas completas de 
        preprocesamiento de datos:
        
        1. 📥 Carga de datos
        2. 🔍 Exploración inicial
        3. 🧹 Limpieza de datos
        4. 🔢 Codificación de variables
        5. 📏 Normalización/Estandarización
        6. ✂️ División train/test
        """
    )


def render_dataset_selector(datasets: list, key: str = "dataset_select") -> str:
    """
    Renderiza un selector de datasets en el sidebar
    
    Args:
        datasets: Lista de nombres de datasets disponibles
        key: Key único para el widget
        
    Returns:
        Dataset seleccionado
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎯 Seleccionar Dataset")
    
    selected = st.sidebar.selectbox(
        "Elige un dataset para procesar:",
        datasets,
        key=key
    )
    
    return selected


def render_processing_options():
    """Renderiza opciones de procesamiento personalizables"""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Opciones de Procesamiento")
    
    options = {
        'test_size': st.sidebar.slider(
            "Tamaño del conjunto de prueba (%)",
            min_value=10,
            max_value=40,
            value=30,
            step=5,
            help="Porcentaje de datos reservados para testing"
        ) / 100,
        
        'random_state': st.sidebar.number_input(
            "Random State",
            min_value=0,
            max_value=999,
            value=42,
            help="Semilla para reproducibilidad"
        ),
        
        'handle_outliers': st.sidebar.checkbox(
            "Manejar outliers",
            value=False,
            help="Detectar y tratar valores atípicos"
        )
    }
    
    return options


def render_download_button(data, filename: str, label: str = "📥 Descargar datos procesados"):
    """
    Renderiza un botón de descarga para datos procesados
    
    Args:
        data: DataFrame o CSV string para descargar
        filename: Nombre del archivo
        label: Texto del botón
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💾 Exportar Datos")
    
    csv = data.to_csv(index=False).encode('utf-8')
    
    st.sidebar.download_button(
        label=label,
        data=csv,
        file_name=filename,
        mime='text/csv'
    )


def render_execution_button(label: str = "▶️ Ejecutar Procesamiento", key: str = "execute_btn"):
    """
    Renderiza un botón destacado para ejecutar el procesamiento
    
    Args:
        label: Texto del botón
        key: Key único para el widget
        
    Returns:
        True si el botón fue presionado
    """
    st.sidebar.markdown("---")
    
    return st.sidebar.button(
        label,
        key=key,
        type="primary",
        use_container_width=True
    )