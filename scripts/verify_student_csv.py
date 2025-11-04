"""
Script para verificar las columnas del dataset de estudiantes
"""

import pandas as pd
from pathlib import Path

def verify_student_dataset():
    """Verifica el contenido del dataset de estudiantes"""
    
    csv_path = Path("data/raw/student-mat.csv")
    
    if not csv_path.exists():
        print(f"❌ Archivo no encontrado: {csv_path}")
        return
    
    print("="*70)
    print("🔍 VERIFICANDO DATASET DE ESTUDIANTES")
    print("="*70)
    print()
    
    try:
        # Intentar leer con diferentes separadores
        separators = [',', ';', '\t']
        df = None
        
        for sep in separators:
            try:
                df = pd.read_csv(csv_path, sep=sep)
                if len(df.columns) > 5:  # Si tiene más de 5 columnas, probablemente es el correcto
                    print(f"✅ CSV leído correctamente con separador: '{sep}'")
                    break
            except:
                continue
        
        if df is None:
            print("❌ No se pudo leer el CSV con ningún separador")
            return
        
        print(f"\n📊 Información del Dataset:")
        print(f"   • Filas: {len(df)}")
        print(f"   • Columnas: {len(df.columns)}")
        
        print(f"\n📋 COLUMNAS ENCONTRADAS ({len(df.columns)}):")
        for i, col in enumerate(df.columns, 1):
            print(f"   {i:2d}. {col}")
        
        # Buscar columnas de notas
        grade_cols = [col for col in df.columns if col.upper() in ['G1', 'G2', 'G3']]
        
        if grade_cols:
            print(f"\n✅ Columnas de notas encontradas:")
            for col in grade_cols:
                print(f"   • {col}")
        else:
            print(f"\n⚠️ NO se encontraron columnas G1, G2, G3")
            print(f"\n🔍 Columnas que contienen números o 'grade':")
            possible_grades = [col for col in df.columns if 'grade' in col.lower() or any(c.isdigit() for c in col)]
            for col in possible_grades:
                print(f"   • {col}")
        
        print(f"\n🔍 Primeras 3 filas:")
        print(df.head(3).to_string())
        
        print(f"\n📊 Tipos de datos:")
        print(df.dtypes)
        
    except Exception as e:
        print(f"❌ Error al leer el archivo: {e}")
        print(f"\n💡 Intenta abrir el CSV manualmente y verifica:")
        print(f"   1. ¿Qué separador usa? (coma, punto y coma, tabulación)")
        print(f"   2. ¿Tiene las columnas G1, G2, G3?")


if __name__ == "__main__":
    verify_student_dataset()