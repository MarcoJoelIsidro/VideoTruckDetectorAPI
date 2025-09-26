from dataclasses import dataclass, field
from typing import List, Optional
from ..config import settings

import numpy as np

@dataclass
class Box:
    x1:int; y1:int; x2:int; y2:int; conf:float

@dataclass
class EventAgg:
    start_real_fi: int
    end_real_fi: int
    max_score: float = 0.0
    max_conf: float = 0.0
    cant_detections: int = 0
    boxes_sample: List[Box] = field(default_factory=list)
    best_real_fi: Optional[int] = None
    best_box: Optional[Box] = None
    best_frame: Optional[np.ndarray] = None

def calculate_score(box: Box, W: int, H: int, 
                   w_conf: float = 0.7, w_area: float = 0.3, w_border: float = 0.2, 
                   border_margin: int = 8) -> float:
    """
    Calcula score compuesto para ranking de detecciones
    
    Args:
        box: Caja de detección
        W, H: Dimensiones de la imagen
        w_conf: Peso para confianza (default: 0.7)
        w_area: Peso para área relativa (default: 0.3)
        w_border: Peso para penalización de bordes (default: 0.2)
        border_margin: Margen en píxeles para considerar toque de borde (default: 8)
    """
    area_rel = max(0.0, float((box.x2 - box.x1) * (box.y2 - box.y1)) / max(1.0, W * H))
    
    touches_border = (box.x1 <= border_margin) or (box.y1 <= border_margin) or \
                    (box.x2 >= W - border_margin) or (box.y2 >= H - border_margin)
    border_pen = 1.0 if touches_border else 0.0
    
    return w_conf * box.conf + w_area * area_rel - w_border * border_pen

def aggregate_truck_events(detections_stream, fps: float, min_gap_s: float, frame_stride: int = 1,
                          score_weights: Optional[dict] = None):
    """
    detections_stream: iterable (logical_idx, real_frame_idx, [Box, ...], frame_matriz) SOLO camiones.
    fps: frames por segundo del video original
    min_gap_s: gap mínimo en segundos
    frame_stride: stride usado en el procesamiento
    score_weights: dict con pesos para el score {'w_conf': 0.7, 'w_area': 0.3, 'w_border': 0.2, 'border_margin': 8}
    
    Devuelve lista de EventAgg con índices de frame REALES.
    """
    if score_weights is None:
        score_weights = {
            'w_conf': getattr(settings, 'score_w_conf', 0.7),
            'w_area': getattr(settings, 'score_w_area', 0.3),
            'w_border': getattr(settings, 'score_w_border', 0.2),
            'border_margin': getattr(settings, 'border_margin_px', 8)
        }
    
    events: List[EventAgg] = []
    open_evt: EventAgg | None = None
    last_seen_logical_idx: int | None = None
    
    gap_frames_logical = int(min_gap_s * fps / frame_stride)
    
    for logical_idx, real_fi, boxes, frame_matriz in detections_stream:
        has_truck = len(boxes) > 0
        
        if has_truck:
            if open_evt is None:
                open_evt = EventAgg(start_real_fi=real_fi, end_real_fi=real_fi, best_frame=frame_matriz)
            else:
                open_evt.end_real_fi = real_fi

            if boxes:
                H, W = frame_matriz.shape[:2]
                
                best_box = None
                best_score = float('-inf')
                max_conf_in_frame = 0.0
                
                for box in boxes:
                    score = calculate_score(box, W, H, **score_weights)
                    max_conf_in_frame = max(max_conf_in_frame, box.conf)
                    
                    if score > best_score:
                        best_score = score
                        best_box = box
                
                if best_box is not None and best_score >= open_evt.max_score:
                    open_evt.max_score = best_score
                    open_evt.best_real_fi = real_fi
                    open_evt.best_box = best_box
                    open_evt.boxes_sample = [best_box]
                    open_evt.best_frame = frame_matriz
                open_evt.cant_detections = open_evt.cant_detections + 1
                open_evt.max_conf = max(open_evt.max_conf, max_conf_in_frame)
            
            last_seen_logical_idx = logical_idx
            
        else:
            if (open_evt is not None and 
                last_seen_logical_idx is not None and 
                (logical_idx - last_seen_logical_idx) > gap_frames_logical):
                
                if open_evt.cant_detections >= settings.min_detections:
                    events.append(open_evt)
                
                open_evt = None
                last_seen_logical_idx = None

    if open_evt and open_evt.cant_detections >= settings.min_detections:
        events.append(open_evt)

    return events