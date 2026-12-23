"""Shared YOLO configuration and JPEG helpers."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

RESEARCH = Path(__file__).resolve().parent
CONFIG_DIR = RESEARCH / "data"
CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(CONFIG_DIR))
os.environ.setdefault("YOLO_OFFLINE", "true")

from ultralytics import YOLO

JPEG_QUALITIES = (95, 75, 50, 30, 15, 5)
WEIGHTS = ("yolo11n.pt", "yolo26n.pt")

PREDICT_OPTIONS = {
    "imgsz": 640,
    "rect": False,
    "conf": 0.25,
    "iou": 0.70,
    "max_det": 300,
    "half": False,
    "augment": False,
    "verbose": False,
}


def decode_image(data):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV could not decode the image.")
    return image


def save_image(path, image, options=()):
    success, data = cv2.imencode(path.suffix, image, options)
    if not success:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(data.tobytes())
