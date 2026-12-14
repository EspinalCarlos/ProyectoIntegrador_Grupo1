# Entrenamiento UD7–UD9 en Colab

1. Abrir Colab_UD7_UD9.ipynb en Google Colab y seleccionar GPU en el tipo de entorno de ejecución.
2. Ejecutar la celda de preparación. Descarga los datos del Equipo 1 indicados en la plantilla oficial o usa el directorio indicado en DATA_DIR. El notebook incorpora los scripts y los instala en ROOT.
3. Ejecutar las celdas de UD7, UD8 y UD9. Opcionalmente, activar SMOKE_TEST para verificar el flujo con una época en un directorio separado.
4. Ejecutar la última celda para generar y descargar el ZIP con métricas, gráficas y pesos. Si se usa un ROOT en Drive, los resultados quedan ahí entre sesiones.

Las particiones de MVTec se leen del manifest. UD7 usa las 13 clases de UD6 y la misma definición de Macro-F1 sobre las clases presentes en prueba. UD8 reconstruye imágenes RGB de 64 × 64 y calibra su umbral con el percentil 95 de los errores de validación en piezas sanas. UD9 usa ventanas de 15 ciclos y las columnas del scaler ya ajustado con train. RMSE y MAE se reportan en ciclos.

Los mejores pesos se seleccionan con validación. Cada script vuelve a cargar los pesos elegidos antes de medir test. UD7 LoRA guarda por separado el adaptador y la cabeza de clasificación. metrics.json identifica el backbone y las clases requeridos para reconstruir el modelo base. Los pesos de UD7 Transfer, UD8 y UD9 se guardan en archivos .pt.

Para usar los scripts con un repositorio que ya contiene data/, copiar backend/services/ y experiments/ en la raíz y ejecutar desde esa raíz:

    python -m experiments.train_ud7 --epochs 12 --batch 16
    python -m experiments.train_ud8 --epochs 30 --batch 16
    python -m experiments.train_ud9 --epochs 25 --batch 64

