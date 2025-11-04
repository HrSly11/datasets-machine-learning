"""
Paths - Gestión centralizada de rutas del proyecto
"""
from pathlib import Path

# Directorio raíz del proyecto
ROOT_DIR = Path(__file__).parent.parent

# Directorios de datos
DATA_DIR = ROOT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

# Directorios de código
CORE_DIR = ROOT_DIR / 'core'
UI_DIR = ROOT_DIR / 'ui'
CONFIG_DIR = ROOT_DIR / 'config'

# Directorios de assets
ASSETS_DIR = ROOT_DIR / 'assets'
IMAGES_DIR = ASSETS_DIR / 'images'
STYLES_DIR = ASSETS_DIR / 'styles'

# Archivos de datos específicos
TITANIC_PATH = RAW_DATA_DIR / 'titanic.csv'
STUDENT_PATH = RAW_DATA_DIR / 'student-mat.csv'

# Archivos procesados
TITANIC_PROCESSED_PATH = PROCESSED_DATA_DIR / 'titanic_processed.csv'
STUDENT_PROCESSED_PATH = PROCESSED_DATA_DIR / 'student_processed.csv'
IRIS_PROCESSED_PATH = PROCESSED_DATA_DIR / 'iris_processed.csv'

# Crear directorios si no existen
def create_directories():
    """Crea los directorios necesarios si no existen"""
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        ASSETS_DIR,
        IMAGES_DIR,
        STYLES_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

# Verificar existencia de archivos de datos
def check_data_files():
    """
    Verifica que existan los archivos de datos necesarios
    
    Returns:
        dict: Diccionario con el estado de cada archivo
    """
    files_status = {
        'titanic': TITANIC_PATH.exists(),
        'student': STUDENT_PATH.exists()
    }
    
    return files_status

# Obtener ruta relativa desde el root
def get_relative_path(absolute_path: Path) -> Path:
    """
    Convierte una ruta absoluta a relativa desde ROOT_DIR
    
    Args:
        absolute_path: Ruta absoluta
        
    Returns:
        Ruta relativa
    """
    try:
        return absolute_path.relative_to(ROOT_DIR)
    except ValueError:
        return absolute_path