"""
UI Package - Capa de Presentación con Streamlit
Contiene componentes reutilizables y vistas para cada ejercicio.
"""

from .components import sidebar, metrics, charts, tables
from .views import home, titanic_view, student_view, iris_view

__all__ = [
    'sidebar',
    'metrics', 
    'charts',
    'tables',
    'home',
    'titanic_view',
    'student_view',
    'iris_view'
]