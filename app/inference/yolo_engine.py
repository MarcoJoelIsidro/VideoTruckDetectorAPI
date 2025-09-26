from ultralytics import YOLO
import torch, cv2, os
from typing import List, Optional, Tuple
from datetime import timedelta
from loguru import logger
from .postprocess import Box, aggregate_truck_events
from .video_reader import frame_iter, get_video_meta
from ..config import settings

from .ocr_engine import ArgentinaPlateOCREngine as OcrEngine

class YoloTruckPipeline:
    def __init__(self):
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        logger.info(f"Dispositivo disponible: {dev}")

        self.vehicle = YOLO(settings.model_vehicle)
        self.plate = YOLO(settings.model_license)
        self.vehicle.to(dev)
        self.plate.to(dev)
        self.dev = dev

        self.use_half = dev.startswith("cuda")
        try:
            if self.use_half:
                self.vehicle.model.half()
                self.plate.model.half()
        except Exception:
            logger.warning("Half precision no soportada; usando FP32.")
            self.use_half = False

        self.ocr = OcrEngine()

        # ---- Hiperparámetros desde settings ----
        self.batch_vehicle = getattr(settings, "batch_size_vehicle", 16)
        self.batch_plate   = getattr(settings, "batch_size_plate", 16)
        self.class_id_vehicle = getattr(settings, "model_vehicle_class", [7])
        self.class_id_plate   = getattr(settings, "model_license_class", [0])

        self.conf_vehicle  = getattr(settings, "conf_vehicle", 0.8)
        self.conf_plate    = getattr(settings, "conf_plate", 0.25)
        
        self.vehicle_min_w = int(getattr(settings, "vehicle_min_w", 0))
        self.vehicle_min_h = int(getattr(settings, "vehicle_min_h", 0))
        self.plate_min_w   = int(getattr(settings, "plate_min_w", 0))
        self.plate_min_h   = int(getattr(settings, "plate_min_h", 0))
        
        self.vehicle_pad   = float(getattr(settings, "vehicle_pad_pct", 0.15))
        self.plate_pad     = float(getattr(settings, "plate_pad_pct", 0.10))
        self.refine_win    = int(getattr(settings, "refine_window_frames", 6))
        self.w_conf        = float(getattr(settings, "score_w_conf", 0.7))
        self.w_area        = float(getattr(settings, "score_w_area", 0.3))
        self.w_border      = float(getattr(settings, "score_w_border", 0.2))
        self.border_margin = int(getattr(settings, "border_margin_px", 8))
        
    # -------------------- helpers --------------------
    def _save_img(self, base_dir: str, fname: str, img_bgr) -> Tuple[Optional[str], Optional[str]]:
        """Guarda imagen y retorna (path, format) o (None, None) si falla"""
        try:
            os.makedirs(base_dir, exist_ok=True)
            path = os.path.join(base_dir, fname)
            ok = cv2.imwrite(path, img_bgr)
            if not ok:
                logger.warning("No se pudo guardar imagen {}", path)
                return None, None
            return path, "jpg"
        except Exception as e:
            logger.exception("Error guardando imagen {}/{}: {}", base_dir, fname, e)
            return None, None

    def _predict_with_fallback(self, model: YOLO, images: List, batch_size: int, **kwargs):
        """Predicción con fallback por OOM reduciendo batch size"""
        bs = max(1, min(batch_size, len(images)))
        while True:
            try:
                return model.predict(source=images, batch=bs, verbose=False, **kwargs)
            except RuntimeError as e:
                if "CUDA out of memory" in str(e) and bs > 1:
                    bs = max(1, bs // 2)
                    try: 
                        torch.cuda.empty_cache()
                    except Exception: 
                        pass
                    logger.warning("OOM, reintentando con batch={}", bs)
                    continue
                raise

    @staticmethod
    def _keep_min_size(box: Box, min_w: int, min_h: int) -> bool:
        """Verifica si la caja cumple tamaño mínimo"""
        w = max(0, box.x2 - box.x1)
        h = max(0, box.y2 - box.y1)
        return (w >= min_w) and (h >= min_h)

    @staticmethod
    def _pad_and_clip(box: Box, W: int, H: int, pad_pct: float) -> Tuple[int,int,int,int]:
        """Aplica padding a una caja y clipea a dimensiones de imagen"""
        w = box.x2 - box.x1
        h = box.y2 - box.y1
        px = int(w * pad_pct)
        py = int(h * pad_pct)
        x1 = max(0, box.x1 - px)
        y1 = max(0, box.y1 - py)
        x2 = min(W, box.x2 + px)
        y2 = min(H, box.y2 + py)
        return x1, y1, x2, y2

    # -------------------- detección vehículos (batch) --------------------
    def _detect_trucks_batch(self, frames_real: List) -> List[List[Box]]:
        """Detecta camiones en batch de frames"""
        try:
            res = self._predict_with_fallback(
                self.vehicle, frames_real, batch_size=self.batch_vehicle, #debug_viz = True,
                conf=self.conf_vehicle,
                classes=self.class_id_vehicle
            )
        except Exception as e:
            logger.exception("Error en detección de vehículos: {}", e)
            return [[] for _ in frames_real]
            
        outs: List[List[Box]] = []
        for idx, r in enumerate(res):
            boxes: List[Box] = []
            if r.boxes is not None and r.boxes.data is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()        # (N, 4)
                confs = r.boxes.conf.cpu().numpy().reshape(-1)  # (N,)

                for bb, cc in zip(xyxy, confs):
                    cand = Box(int(round(bb[0])), int(round(bb[1])),
                            int(round(bb[2])), int(round(bb[3])), float(cc))
                    if self._keep_min_size(cand, self.vehicle_min_w, self.vehicle_min_h):
                        boxes.append(cand)
            outs.append(boxes)
            
        return outs

    def _detect_plate_batch(self, rois: List) -> List[Optional[Box]]:
        """Detecta patentes en batch de ROIs de vehículos"""
        if not rois: 
            return []
            
        try:
            res = self._predict_with_fallback(
                self.plate, rois, batch_size=self.batch_plate,
                conf=self.conf_plate,
                classes=self.class_id_plate
            )
        except Exception as e:
            logger.exception("Error en detección de patentes: {}", e)
            return [None for _ in rois]
            
        outs: List[Optional[Box]] = []
        for r in res:
            best: Optional[Box] = None
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.detach().cpu().numpy()        # (N, 4)
                confs = r.boxes.conf.detach().cpu().numpy().reshape(-1)  # (N,)

                for bb, cc in zip(xyxy, confs):
                    cand = Box(int(round(bb[0])), int(round(bb[1])),
                            int(round(bb[2])), int(round(bb[3])), float(cc))
                    if not self._keep_min_size(cand, self.plate_min_w, self.plate_min_h):
                        continue
                    if (best is None) or (cand.conf > best.conf):
                        best = cand
            outs.append(best)

        return outs

    # -------------------- pipeline principal --------------------
    def run_video(
        self, job_id: str, path: str, video_start_time, frame_stride: int,
        min_gap_s: float, save_frame: bool, save_lp: bool, save_vehicle: bool, progress_cb=None
    ):
        logger.info("Iniciando procesamiento de {} con stride={}, gap={}s", path, frame_stride, min_gap_s)
        
        try:
            fps, frames, duration = get_video_meta(path)
            logger.info("Video: {:.1f}fps, {} frames, {:.1f}s", fps, frames, duration)
        except Exception as e:
            logger.exception("Error obteniendo metadatos de {}: {}", path, e)
            raise
            
        base_img_dir = os.path.join(settings.images_dir, job_id)

        def det_stream():
            buf_logical, buf_real, buf_imgs = [], [], []
            
            try:
                for logical_idx, real_idx, frame in frame_iter(path, stride=frame_stride):
                    buf_logical.append(logical_idx)
                    buf_real.append(real_idx)
                    buf_imgs.append(frame)
                    
                    if len(buf_imgs) >= self.batch_vehicle:
                        for j, boxes in enumerate(self._detect_trucks_batch(buf_imgs)):
                            frame_matriz = buf_imgs[j]
                            if progress_cb and frames > 0:
                                progress_cb(min(0.999, buf_real[j] / max(1, frames)))
                            yield buf_logical[j], buf_real[j], boxes, frame_matriz
                        buf_logical.clear()
                        buf_real.clear() 
                        buf_imgs.clear()
                        
                # Procesar batch final
                if buf_imgs:
                    for j, boxes in enumerate(self._detect_trucks_batch(buf_imgs)):
                        frame_matriz = buf_imgs[j]  # El frame está disponible en buf_imgs
                        if progress_cb and frames > 0:
                            progress_cb(min(0.999, buf_real[j] / max(1, frames)))
                        yield buf_logical[j], buf_real[j], boxes, frame_matriz
            except Exception as e:
                logger.exception("Error en stream de detección: {}", e)
                raise

        events_agg = aggregate_truck_events(
            det_stream(), 
            fps=fps, 
            min_gap_s=min_gap_s, 
            frame_stride=frame_stride,
            score_weights={
                'w_conf': self.w_conf,
                'w_area': self.w_area,
                'w_border': self.w_border,
                'border_margin': self.border_margin
            }
        )

        roi_list, roi_meta = [], []
        frame_info_list  = [{"enable": bool(save_frame),  "path": None, "format": None} for _ in events_agg]
        vehicle_info_list = [{"enable": bool(save_vehicle), "path": None, "format": None} for _ in events_agg]
        plate_info_list  = [{"enable": bool(save_lp),     "path": None, "format": None} for _ in events_agg]
        ocr_list = [{"value": "", "confianza": 0.0, "size": {"width": 0, "height": 0}, "validation": {"is_valid_argentina": False}} for _ in events_agg]

        truck_events = []

        event_id = 1
        for evt_idx, ev in enumerate(events_agg):
            best_real_fi, best_box, best_frame = ev.best_real_fi, ev.best_box, ev.best_frame

            if best_frame is not None:
                H, W = best_frame.shape[:2]
                
                if save_frame:
                    p, f = self._save_img(base_img_dir, f"{job_id}_evt{event_id}_frame.jpg", best_frame)
                    frame_info_list[evt_idx].update({"path": p, "format": f})

                if best_box is not None:
                    x1, y1, x2, y2 = self._pad_and_clip(best_box, W, H, self.vehicle_pad)
                    vh = best_frame[y1:y2, x1:x2]
                    
                    if vh.size > 0:
                        roi_list.append(vh)
                        roi_meta.append({"event_index": evt_idx, "frame_dims": (W, H)})
                        
                        if save_vehicle:
                            p, f = self._save_img(base_img_dir, f"{job_id}_evt{event_id}_vehicle.jpg", vh)
                            vehicle_info_list[evt_idx].update({"path": p, "format": f})
            
            ev.best_real_fi, ev.best_box, ev.best_frame = best_real_fi, best_box, best_frame
            event_id += 1

        plates = self._detect_plate_batch(roi_list) if roi_list else []

        for i, pb in enumerate(plates):
            if pb is None: 
                continue
            try:
                vh = roi_list[i]
                h, w = vh.shape[:2]
                x1, y1, x2, y2 = self._pad_and_clip(pb, w, h, self.plate_pad)
                lp = vh[y1:y2, x1:x2]
                
                if lp.size > 0:
                    evt_idx = roi_meta[i]["event_index"]

                    if save_lp:
                        p, f = self._save_img(base_img_dir, f"{job_id}_evt{evt_idx+1}_license.jpg", lp)
                        plate_info_list[evt_idx].update({"path": p, "format": f})

                    ocr_list[evt_idx] = self.ocr.run(lp)
            except Exception as e:
                logger.exception("Error procesando patente para evento {}: {}", i+1, e)
                continue

        event_id = 1
        for i, ev in enumerate(events_agg):
            start_sec = ev.start_real_fi / fps
            end_sec = ev.end_real_fi / fps
            start_dt = video_start_time + timedelta(seconds=start_sec)
            end_dt = video_start_time + timedelta(seconds=end_sec)
            boxes_payload = [vars(ev.best_box)] if ev.best_box is not None else []
            
            truck_events.append({
                "event_id": event_id,
                "start_time": start_dt,
                "end_time": end_dt,
                "duration_sec": max(0.0, end_sec - start_sec),
                "max_conf": ev.max_conf,
                "max_score": ev.max_score,
                "cant_detections": ev.cant_detections,
                "boxes_sample": boxes_payload,
                "ocr": ocr_list[i],
                "image_license_plate": plate_info_list[i],
                "image_vehicle": vehicle_info_list[i],
                "image_frame": frame_info_list[i]
            })
            event_id += 1

        video_end_time = video_start_time + timedelta(seconds=duration)
        
        logger.info("Procesamiento completado: {} eventos finales", len(truck_events))
        return {
            "duration_sec": duration,
            "start_time": video_start_time,
            "end_time": video_end_time,
            "truck_events": truck_events
        }