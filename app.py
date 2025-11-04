"""
Aplicación Principal - Home Page
Punto de entrada para la aplicación Streamlit multi-page
"""
import streamlit as st
import sys
from pathlib import Path

# Agregar el directorio actual al path
sys.path.insert(0, str(Path(__file__).parent))

# Configuración de la página principal
st.set_page_config(
    page_title="ML Data Processing",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://docs.streamlit.io',
        'Report a bug': None,
        'About': """
        # Procesamiento de Datasets en Machine Learning
        
        Aplicación interactiva para el preprocesamiento de datos.
        
        Desarrollado con Python, Pandas, Scikit-learn y Streamlit.
        """
    }
)

# Cargar CSS personalizado si existe
try:
    with open("assets/styles/custom.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# Importar y renderizar la vista home
from ui.views import home

home.render()