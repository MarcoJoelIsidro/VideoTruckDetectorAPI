from typing import List, Tuple
import cv2
from loguru import logger
import numpy as np

def get_video_meta(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frames / fps if frames > 0 else 0.0
    cap.release()
    return fps, frames, duration

def frame_iter(path: str, stride: int = 1):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    
    real_idx = 0
    logical_idx = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if stride <= 1 or (real_idx % stride == 0):
                yield logical_idx, real_idx, frame
                logical_idx += 1
            
            real_idx += 1
    finally:
        cap.release()