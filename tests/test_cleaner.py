"""
Tests para el módulo cleaner
Ejemplo de estructura de testing
"""
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Agregar el directorio raíz al path
root_path = Path(__file__).parent.parent
sys.path.insert(0, str(root_path))

from core.data_processing import cleaner


class TestDropColumns:
    """Tests para la función drop_columns"""
    
    def test_drop_existing_columns(self):
        """Test: Eliminar columnas existentes"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4, 5, 6],
            'C': [7, 8, 9]
        })
        
        result = cleaner.drop_columns(df, ['A', 'C'])
        
        assert 'B' in result.columns
        assert 'A' not in result.columns
        assert 'C' not in result.columns
        assert len(result.columns) == 1
    
    def test_drop_non_existing_columns(self):
        """Test: Intentar eliminar columnas que no existen"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4, 5, 6]
        })
        
        result = cleaner.drop_columns(df, ['C', 'D'])
        
        # No debe fallar, simplemente no elimina nada
        assert len(result.columns) == 2


class TestRemoveDuplicates:
    """Tests para la función remove_duplicates"""
    
    def test_remove_duplicates_with_duplicates(self):
        """Test: Eliminar filas duplicadas"""
        df = pd.DataFrame({
            'A': [1, 2, 2, 3],
            'B': [4, 5, 5, 6]
        })
        
        result = cleaner.remove_duplicates(df)
        
        assert len(result) == 3
        assert not result.duplicated().any()
    
    def test_remove_duplicates_without_duplicates(self):
        """Test: Dataset sin duplicados"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4, 5, 6]
        })
        
        result = cleaner.remove_duplicates(df)
        
        assert len(result) == 3


class TestHandleMissingValues:
    """Tests para la función handle_missing_values"""
    
    def test_fill_with_mean(self):
        """Test: Rellenar con media"""
        df = pd.DataFrame({
            'A': [1, 2, np.nan, 4]
        })
        
        result = cleaner.handle_missing_values(df, default_strategy='mean')
        
        assert not result['A'].isnull().any()
        assert result['A'].iloc[2] == 2.333333333333333  # (1+2+4)/3
    
    def test_fill_with_mode(self):
        """Test: Rellenar con moda"""
        df = pd.DataFrame({
            'A': ['a', 'b', 'a', np.nan, 'a']
        })
        
        result = cleaner.handle_missing_values(df, default_strategy='mode')
        
        assert not result['A'].isnull().any()
        assert result['A'].iloc[3] == 'a'
    
    def test_no_missing_values(self):
        """Test: Dataset sin valores faltantes"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4, 5, 6]
        })
        
        result = cleaner.handle_missing_values(df)
        
        assert result.equals(df)


class TestDetectOutliersIQR:
    """Tests para la función detect_outliers_iqr"""
    
    def test_detect_outliers(self):
        """Test: Detectar outliers con IQR"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5, 100]  # 100 es un outlier
        })
        
        outliers = cleaner.detect_outliers_iqr(df, 'A', threshold=1.5)
        
        assert outliers.iloc[-1] == True  # El 100 debe ser detectado
        assert outliers.sum() >= 1
    
    def test_no_outliers(self):
        """Test: Dataset sin outliers"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5]
        })
        
        outliers = cleaner.detect_outliers_iqr(df, 'A', threshold=1.5)
        
        assert outliers.sum() == 0


class TestCheckDataQuality:
    """Tests para la función check_data_quality"""
    
    def test_quality_report(self):
        """Test: Generar reporte de calidad"""
        df = pd.DataFrame({
            'A': [1, 2, 3, np.nan],
            'B': [4, 5, 5, 6],
            'C': ['x', 'y', 'z', 'w']
        })
        
        report = cleaner.check_data_quality(df)
        
        assert report['total_rows'] == 4
        assert report['total_columns'] == 3
        assert report['missing_values'] == 1
        assert report['duplicates'] == 1
        assert report['numeric_columns'] == 2
        assert report['categorical_columns'] == 1


# Fixture de ejemplo
@pytest.fixture
def sample_dataframe():
    """Fixture: DataFrame de ejemplo para tests"""
    return pd.DataFrame({
        'num1': [1, 2, 3, 4, 5],
        'num2': [10, 20, 30, 40, 50],
        'cat1': ['a', 'b', 'c', 'd', 'e']
    })


def test_with_fixture(sample_dataframe):
    """Test usando fixture"""
    assert len(sample_dataframe) == 5
    assert 'num1' in sample_dataframe.columns


if __name__ == "__main__":
    # Ejecutar tests
    pytest.main([__file__, '-v'])