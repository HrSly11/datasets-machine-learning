"""
Página Streamlit: Iris Dataset
Esta página llama a la vista iris_view
"""
import streamlit as st
import sys
from pathlib import Path

# Configurar el path
root_path = Path(__file__).parent.parent
sys.path.insert(0, str(root_path))

# Configuración de la página
st.set_page_config(
    page_title="Iris Dataset",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Importar y renderizar la vista
from ui.views import iris_view

iris_view.render()