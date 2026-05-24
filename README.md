# Beverage Containers Detection — YOLOv11

Detección de contenedores de bebidas en tiempo real usando YOLOv11 y un dataset de Roboflow con 6,543 imágenes anotadas en 9 clases.

Proyecto desarrollado siguiendo la metodología **CRISP-DM** como parte del curso de Inteligencia Artificial — Universidad EIA.

**Autor:** Camilo Valencia  
**Modelo:** YOLOv11m (Ultralytics)  
**Dataset:** [Beverage Containers — Roboflow](https://universe.roboflow.com/camilo-valencia58-eia-edu-co/beverage-containers-3atxb-dlsaq)

---

## Resultados del Modelo

| Métrica | Valor |
|---------|-------|
| mAP@50 | **0.974** |
| mAP@50-95 | **0.904** |
| Precision | **0.939** |
| Recall | **0.919** |

### Resultados por Clase

| Clase | Imágenes | Instancias | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|----------|------------|-----------|--------|--------|-----------|
| bottle-glass | 82 | 116 | 0.892 | 0.922 | 0.971 | 0.884 |
| bottle-plastic | 82 | 101 | 0.927 | 0.878 | 0.968 | 0.876 |
| cup-disposable | 66 | 106 | 0.912 | 0.896 | 0.973 | 0.890 |
| cup-handle | 93 | 105 | 0.934 | 0.981 | 0.993 | 0.955 |
| glass-mug | 81 | 138 | 0.927 | 0.920 | 0.968 | 0.889 |
| glass-normal | 97 | 125 | 0.973 | 0.879 | 0.961 | 0.901 |
| glass-wine | 85 | 120 | 0.951 | 0.950 | 0.980 | 0.879 |
| gym bottle | 56 | 82 | 0.962 | 0.934 | 0.970 | 0.921 |
| tin can | 62 | 79 | 0.973 | 0.911 | 0.979 | 0.942 |

---

## Metodología CRISP-DM

### Fase 1 — Comprensión del Negocio

El objetivo es construir un sistema de detección visual capaz de identificar y clasificar 9 tipos de contenedores de bebidas en imágenes. Esto tiene aplicaciones en reciclaje automatizado, gestión de residuos y clasificación de materiales.

**Pregunta analítica:** ¿Es posible detectar y clasificar contenedores de bebidas en imágenes con alta precisión usando deep learning?

**Métrica de éxito:** mAP@50 > 0.90

### Fase 2 — Comprensión de los Datos

El dataset fue obtenido de Roboflow y contiene 6,543 imágenes anotadas en formato YOLO con 9 clases de contenedores de bebidas.

| Split | Imágenes | Etiquetas |
|-------|----------|-----------|
| Train | 4,587 | 4,587 |
| Validation | 1,303 | 1,303 |
| Test | 653 | 653 |

Las imágenes fueron redimensionadas a 640x640 píxeles. El dataset incluye variedad de ángulos, fondos e iluminación.

### Fase 3 — Preparación de los Datos

El dataset fue preparado en Roboflow con las siguientes configuraciones:
- Redimensionamiento a 640x640 (Stretch)
- Formato de anotación: YOLOv11
- Split automático: 70% train / 20% val / 10% test

La augmentación se aplicó durante el entrenamiento (no en Roboflow) para mayor control.

### Fase 4 — Modelado

**Arquitectura:** YOLOv11m (Medium) — 20M parámetros, 67.7 GFLOPs  
**Entorno:** Google Colab con GPU Tesla T4 (15GB VRAM)  
**Tiempo de entrenamiento:** ~5.9 horas (100 epochs)

Hiperparámetros de entrenamiento:

| Parámetro | Valor | Justificación |
|-----------|-------|---------------|
| epochs | 100 | Con early stopping (patience=20) |
| imgsz | 640 | Balance entre detalle y memoria |
| batch | 16 | Máximo para T4 con imgsz=640 |
| optimizer | auto (SGD) | Default de Ultralytics |
| mosaic | 1.0 | Combina 4 imágenes para más contexto |
| mixup | 0.15 | Mezcla suave entre pares |
| copy_paste | 0.3 | Más variedad de objetos |
| cos_lr | True | Learning rate con cosine annealing |
| warmup_epochs | 5 | Estabiliza el inicio del entrenamiento |

### Fase 5 — Evaluación

El modelo alcanzó un mAP@50 de **0.974** en el set de test, superando ampliamente la métrica de éxito (0.90). Todas las clases superan 0.96 en mAP@50. La clase con mejor desempeño es `cup-handle` (0.993) y la de menor es `glass-normal` (0.961).

No se detectaron problemas significativos de overfitting: las curvas de loss de entrenamiento y validación convergen de forma estable.

### Fase 6 — Despliegue

El modelo fue exportado en dos formatos:
- **PyTorch** (`best.pt`) — para inferencia local con webcam
- **ONNX** (`best.onnx`) — para despliegue multiplataforma

Se incluye un script `detectar_en_vivo.py` para detección en tiempo real usando webcam de PC o cámara de celular vía IP Webcam.

---

## Estructura del Repositorio

```
├── README.md                        # Este archivo
├── .gitignore                       # Archivos excluidos
├── Beverage_YOLO_v3_roboflow.ipynb  # Notebook de entrenamiento (Colab)
└── detectar_en_vivo.py              # Detección en tiempo real
```

> **Nota:** El modelo entrenado (`best.pt`) no se incluye en el repositorio por su tamaño. Descárgalo desde [Google Drive](https://drive.google.com/file/d/1B7tvDU3MZxynsc6uLM1fZ-MQklrecisE/view?usp=sharing) y colócalo en `weights/best.pt`.

---

## Cómo Usar

### 1. Descargar el modelo entrenado

El modelo (`best.pt`, ~40MB) está disponible en Google Drive:  
[Descargar best.pt](https://drive.google.com/file/d/1B7tvDU3MZxynsc6uLM1fZ-MQklrecisE/view?usp=sharing)

Colócalo en `weights/best.pt` antes de ejecutar la detección.

### 2. Entrenamiento (Google Colab)

Abrir `Beverage_YOLO_v3_roboflow.ipynb` en Google Colab con GPU T4. El notebook descarga el dataset automáticamente desde Roboflow, entrena y evalúa.

### 3. Detección en Tiempo Real (PC local)

```bash
# Instalar dependencias
pip install ultralytics opencv-python

# Detección con webcam del PC
python detectar_en_vivo.py

# Detección con cámara del celular (requiere IP Webcam app)
python detectar_en_vivo.py --source http://TU_IP:8080/video
```

### 4. Inferencia en una Imagen

```python
from ultralytics import YOLO

model = YOLO('weights/best.pt')
results = model.predict('tu_imagen.jpg', conf=0.25)
results[0].show()
```

---

## Requisitos

- Python 3.10+
- ultralytics >= 8.4
- opencv-python
- torch >= 2.0
- Google Colab con GPU T4 (para entrenamiento)

---

## Tecnologías

- **YOLOv11** (Ultralytics) — Detección de objetos
- **Roboflow** — Gestión y anotación del dataset
- **Google Colab** — Entrenamiento con GPU
- **OpenCV** — Detección en tiempo real
- **ONNX** — Exportación multiplataforma
