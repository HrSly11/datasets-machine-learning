"""
Settings - Configuración general del proyecto
"""

# Configuración de división de datos
DEFAULT_TEST_SIZE = 0.3
DEFAULT_RANDOM_STATE = 42

# Configuración específica por dataset
TITANIC_CONFIG = {
    'test_size': 0.3,
    'random_state': 42,
    'columns_to_drop': ['Name', 'Ticket', 'Cabin', 'PassengerId'],
    'categorical_columns': ['Sex', 'Embarked'],
    'numeric_columns': ['Age', 'Fare'],
    'target_column': 'Survived'
}

STUDENT_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'target_column': 'G3',
    'grade_columns': ['G1', 'G2', 'G3'],
    'categorical_columns': ['school', 'sex', 'address', 'famsize', 'Pstatus', 
                           'Mjob', 'Fjob', 'reason', 'guardian', 
                           'schoolsup', 'famsup', 'paid', 'activities', 
                           'nursery', 'higher', 'internet', 'romantic']
}

IRIS_CONFIG = {
    'test_size': 0.3,
    'random_state': 42,
    'feature_names': ['sepal length (cm)', 'sepal width (cm)', 
                     'petal length (cm)', 'petal width (cm)'],
    'target_names': ['setosa', 'versicolor', 'virginica']
}

# Configuración de visualización
PLOT_STYLE = 'seaborn-v0_8'
FIGURE_DPI = 100
DEFAULT_BINS = 30

# Configuración de procesamiento
OUTLIER_METHOD = 'iqr'  # 'iqr' o 'zscore'
OUTLIER_THRESHOLD = 1.5  # Para IQR
ZSCORE_THRESHOLD = 3  # Para Z-score

# Configuración de encoding
ENCODING_METHOD = 'onehot'  # 'onehot' o 'label'

# Configuración de escalado
SCALER_METHOD = 'standard'  # 'standard' o 'minmax'

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'