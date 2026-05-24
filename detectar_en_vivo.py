"""
Beverage Containers Detection — Detección en tiempo real
=========================================================
Detecta contenedores de bebidas usando YOLOv11 con webcam del PC
o cámara del celular vía IP Webcam.

Uso:
    python detectar_en_vivo.py                                    # Webcam del PC
    python detectar_en_vivo.py --source http://192.168.1.5:8080/video  # Celular (IP Webcam)
    python detectar_en_vivo.py --source video.mp4                 # Archivo de video
    python detectar_en_vivo.py --conf 0.4                         # Cambiar umbral de confianza

Requisitos:
    pip install ultralytics opencv-python
"""

import argparse
import os
from ultralytics import YOLO
import cv2


def main():
    parser = argparse.ArgumentParser(description='Beverage Containers Detection en tiempo real')
    parser.add_argument('--source', type=str, default='0',
                        help='Fuente de video: 0 (webcam), URL de IP Webcam, o ruta a video')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Umbral de confianza (default: 0.25)')
    parser.add_argument('--model', type=str, default=None,
                        help='Ruta al modelo .pt (default: weights/best.pt)')
    args = parser.parse_args()

    # Buscar el modelo
    if args.model:
        model_path = args.model
    else:
        # Buscar en ubicaciones comunes
        candidates = [
            'weights/best.pt',
            'best.pt',
            os.path.join(os.path.dirname(__file__), 'weights', 'best.pt'),
            os.path.join(os.path.dirname(__file__), 'best.pt'),
        ]
        model_path = next((p for p in candidates if os.path.exists(p)), None)
        if model_path is None:
            print("Error: No se encontro best.pt")
            print("Coloca el archivo en weights/best.pt o usa --model <ruta>")
            return

    print(f"Cargando modelo: {model_path}")
    model = YOLO(model_path)

    # Configurar fuente de video
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: No se pudo abrir la fuente de video: {args.source}")
        if isinstance(source, str) and 'http' in source:
            print("Verifica que la app IP Webcam este corriendo y la IP sea correcta.")
        return

    print("Detectando... Presiona 'q' para salir")
    print(f"Umbral de confianza: {args.conf}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=args.conf, verbose=False)
        annotated = results[0].plot()

        # Mostrar conteo de detecciones
        n_detections = len(results[0].boxes)
        cv2.putText(annotated, f'Detecciones: {n_detections}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Beverage Detection - Press Q to quit', annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Deteccion finalizada.")


if __name__ == '__main__':
    main()
