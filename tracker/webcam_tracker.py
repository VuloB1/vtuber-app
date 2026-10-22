"""Tracking por webcam: MediaPipe Face Landmarker -> UDP con el formato de iFacialMocap.

Uso: .venv\\Scripts\\python.exe webcam_tracker.py [--cam 0] [--port 49983] [--preview]
El runtime lo recibe igual que si fuera el iPhone.
"""
import argparse
import math
import socket
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

ap = argparse.ArgumentParser()
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--port", type=int, default=49983)
ap.add_argument("--preview", action="store_true", help="muestra la camara (cuesta CPU)")
ap.add_argument("--no-swap", action="store_true", help="no cruzar izquierda/derecha (MediaPipe nombra los lados por la imagen, ARKit por la persona)")
args = ap.parse_args()

landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="face_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
)

cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit(f"no se pudo abrir la camara {args.cam}")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
dest = ("127.0.0.1", args.port)


def ios_name(n: str) -> str:
    # MediaPipe: eyeBlinkLeft -> iFacialMocap: eyeBlink_L. MediaPipe llama "Left" al lado izquierdo de la imagen
    # (el derecho de la persona), asi que se cruzan para que el avatar haga de espejo.
    left, right = ("_R", "_L") if not args.no_swap else ("_L", "_R")
    return n[:-4] + left if n.endswith("Left") else n[:-5] + right if n.endswith("Right") else n


def euler(m):
    """Grados (pitch, yaw, roll) desde la matriz de transformacion de la cara."""
    r = m[:3, :3]
    return (
        math.degrees(math.atan2(-r[1][2], r[2][2])),
        math.degrees(math.atan2(r[0][2], r[2][2])),
        math.degrees(math.atan2(r[1][0], r[0][0])),
    )


start, frames, last_report = time.time(), 0, time.time()
print(f"camara {args.cam} abierta; enviando a {dest[0]}:{dest[1]}. Ctrl+C para salir.")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = landmarker.detect_for_video(img, int((time.time() - start) * 1000))
        if res.face_blendshapes:
            parts = [f"{ios_name(c.category_name)}-{int(c.score * 100)}" for c in res.face_blendshapes[0] if c.category_name != "_neutral"]
            if res.facial_transformation_matrixes:
                p, y, r = euler(res.facial_transformation_matrixes[0])
                parts.append(f"=head#{p:.2f},{y:.2f},{r:.2f},0,0,0")
            sock.sendto(("|".join(parts) + "|").encode(), dest)
            frames += 1
        if time.time() - last_report > 3:
            print(f"{frames / (time.time() - last_report):.1f} paquetes/s" if frames else "no veo ninguna cara")
            frames, last_report = 0, time.time()
        if args.preview:
            cv2.imshow("webcam", frame)
            if cv2.waitKey(1) == 27:
                break
except KeyboardInterrupt:
    pass
cap.release()
