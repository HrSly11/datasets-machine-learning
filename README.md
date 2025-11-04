# 🤖 Procesamiento de Datasets en Machine Learning

Aplicación interactiva para el preprocesamiento de datos en Machine Learning, desarrollada con Python, Pandas, Scikit-learn y Streamlit.

## 📋 Descripción

Este proyecto implementa un flujo completo de preprocesamiento de datos aplicado a tres datasets clásicos:

- 🚢 **Titanic**: Predicción de supervivencia de pasajeros
- 📚 **Student Performance**: Predicción de notas finales
- 🌸 **Iris**: Clasificación de especies de flores

## 🪜 Etapas del Procesamiento

1. **📥 Carga del Dataset**: Importación desde CSV o sklearn
2. **🔍 Exploración Inicial**: Análisis de estructura y tipos de datos
3. **🧹 Limpieza**: Manejo de nulos, duplicados y outliers
4. **🔢 Codificación**: Label Encoding y One-Hot Encoding
5. **📏 Normalización**: StandardScaler y MinMaxScaler
6. **✂️ División**: Train/Test split con estratificación

## 🏗️ Estructura del Proyecto

```
proyecto-ml-procesamiento/
│
├── 📂 data/
│   ├── raw/                    # Datos originales
│   │   ├── titanic.csv
│   │   ├── student-mat.csv
│   │   └── .gitkeep
│   │
│   └── processed/              # Datos procesados
│       └── .gitkeep
│
├── 📂 core/                    # Lógica pura (sin Streamlit)
│   ├── data_processing/        # Utilidades de procesamiento
│   │   ├── loader.py           # Carga de datos
│   │   ├── cleaner.py          # Limpieza
│   │   ├── encoder.py          # Codificación
│   │   ├── scaler.py           # Normalización
│   │   └── splitter.py         # División
│   │
│   └── exercises/              # Implementación de ejercicios
│       ├── titanic.py          
│       ├── student.py          
│       └── iris.py             
│
├── 📂 ui/                      # Capa de presentación
│   ├── components/             # Componentes reutilizables
│   │   ├── sidebar.py          
│   │   ├── metrics.py          
│   │   ├── charts.py           
│   │   └── tables.py           
│   │
│   └── views/                  # Vistas de cada ejercicio
│       ├── home.py             
│       ├── titanic_view.py     
│       ├── student_view.py     
│       └── iris_view.py        
│
├── 📂 pages/                   # Páginas Streamlit
│   ├── 1_🚢_Titanic.py
│   ├── 2_📚_Student.py
│   └── 3_🌸_Iris.py
│
├── 📂 config/                  # Configuración
│   ├── settings.py             
│   └── paths.py                
│
├── app.py                      # Página principal
├── requirements.txt            
└── README.md
```

## 🚀 Instalación

### Requisitos previos
- Python 3.8 o superior
- pip

### Pasos

1. **Clonar el repositorio**:
```bash
git clone <url-del-repositorio>
cd proyecto-ml-procesamiento
```

2. **Crear entorno virtual** (recomendado):
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Instalar dependencias**:
```bash
pip install -r requirements.txt
```

4. **Descargar los datasets**:
   - **Titanic**: [Kaggle - Titanic Dataset](https://www.kaggle.com/c/titanic/data)
   - **Student Performance**: [UCI - Student Performance](https://archive.ics.uci.edu/ml/datasets/Student+Performance)
   
   Coloca los archivos en `data/raw/`:
   - `titanic.csv`
   - `student-mat.csv`

   > **Nota**: El dataset Iris se carga automáticamente desde sklearn.

## 🎯 Uso

### Ejecutar la aplicación

```bash
streamlit run app.py
```

La aplicación se abrirá en tu navegador en `http://localhost:8501`

### Navegación

1. **Página Principal**: Selecciona un dataset
2. **Configuración**: Ajusta parámetros en el sidebar
3. **Procesamiento**: Presiona el botón para ejecutar
4. **Exploración**: Navega por los tabs para ver resultados
5. **Descarga**: Exporta los datos procesados

## 📊 Características

### Dataset Titanic 🚢
- ✅ Eliminación de columnas irrelevantes
- ✅ Manejo de valores nulos (media/moda)
- ✅ Label Encoding para Sex y Embarked
- ✅ Estandarización de Age y Fare
- ✅ División 70/30 estratificada

### Dataset Student 📚
- ✅ Eliminación de duplicados
- ✅ One-Hot Encoding de variables categóricas
- ✅ Normalización a rango [0,1]
- ✅ Análisis de correlación G1-G2-G3
- ✅ División 80/20

### Dataset Iris 🌸
- ✅ Carga desde sklearn
- ✅ Estandarización con StandardScaler
- ✅ Gráfico sepal length vs petal length
- ✅ Matriz de correlación
- ✅ División 70/30 estratificada

## 🛠️ Tecnologías

- **Python 3.8+**
- **Pandas**: Manipulación de datos
- **NumPy**: Operaciones numéricas
- **Scikit-learn**: Preprocesamiento y ML
- **Streamlit**: Interfaz web interactiva
- **Matplotlib/Seaborn**: Visualizaciones

## 📖 Documentación de Módulos

### `core/data_processing/`

#### `loader.py`
- `load_csv()`: Carga archivos CSV
- `load_iris_dataset()`: Carga Iris desde sklearn
- `get_dataset_info()`: Info básica del dataset

#### `cleaner.py`
- `drop_columns()`: Elimina columnas
- `remove_duplicates()`: Elimina duplicados
- `handle_missing_values()`: Maneja nulos
- `detect_outliers_iqr()`: Detecta outliers

#### `encoder.py`
- `label_encode()`: Label Encoding
- `onehot_encode()`: One-Hot Encoding
- `binary_encode()`: Encoding binario

#### `scaler.py`
- `standardize()`: StandardScaler
- `normalize()`: MinMaxScaler
- `robust_scale()`: RobustScaler

#### `splitter.py`
- `split_data()`: División train/test
- `validate_split()`: Valida división

## 🧪 Testing

Para ejecutar tests (si están implementados):
```bash
pytest tests/
```

## 📝 Notas Importantes

1. **Datasets requeridos**: Debes descargar titanic.csv y student-mat.csv manualmente
2. **Rutas**: Las rutas están configuradas en `config/paths.py`
3. **Configuración**: Parámetros por defecto en `config/settings.py`
4. **Separación de capas**: Core (lógica) separado de UI (presentación)

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:
1. Fork el proyecto
2. Crea una rama para tu feature
3. Commit tus cambios
4. Push a la rama
5. Abre un Pull Request

## 📄 Licencia

Este proyecto es para fines educativos.

## 👨‍💻 Autor

Desarrollado como parte de un ejercicio de Machine Learning.

## 📧 Contacto

Para preguntas o sugerencias, abre un issue en el repositorio.

---

**⭐ Si este proyecto te fue útil, considera darle una estrella!**