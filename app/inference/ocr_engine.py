import re
from typing import Dict, Any, List, Tuple, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.utils import logging as hf_logging
import contextlib
from ..config import settings

@contextlib.contextmanager
def quiet_transformers():
    prev = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        yield
    finally:
        hf_logging.set_verbosity(prev)

class ArgentinaPlateOCREngine:
    """
    OCR de patentes usando TrOCR (Hugging Face).
    - Priorizamos calidad: modelo "large" por defecto + beam search.
    - Preprocesamiento para ROIs muy angostos (~20 px de ancho).
    - Validación y correcciones para patentes argentinas (vehículos pesados):
        * Formato Mercosur: LLNNNLL (dos letras, tres números, dos letras)
        * Formato Antiguo:  LLLNNN  (tres letras, tres números)
      (Motos y diplomáticas NO se consideran válidas aquí).
    """
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        target_width: Optional[int] = None,
        max_upscale: Optional[int] = None,
        num_beams: Optional[int] = None,
    ) -> None:
        self.model_name = model_name or getattr(settings, "trocr_model", "./models/trocr-large-printed")
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.target_w = int(target_width or getattr(settings, "plate_target_width", 240))
        self.max_upscale = int(max_upscale or getattr(settings, "plate_max_upscale", 8))
        self.num_beams = int(num_beams or getattr(settings, "trocr_num_beams", 8))

        self.processor = TrOCRProcessor.from_pretrained(self.model_name, local_files_only=True, use_fast=True)
        with quiet_transformers():
            self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name, local_files_only=True)
        
        self.model.to(self.device)
        self.model.eval()

    def _preprocess(self, img_bgr: np.ndarray) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Recibe ROI BGR de la patente (ya recortada).
        Retorna PIL.Image lista para TrOCR + metadatos de tamaño.
        """
        h, w = img_bgr.shape[:2]

        relacion = min(1.0, float(w) / max(1.0, self.target_w))
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if w < self.target_w:
            scale = int(np.clip(np.ceil(self.target_w / max(1.0, w)), 2, self.max_upscale))
            new_w, new_h = int(w * scale), int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        den = cv2.fastNlMeansDenoising(gray, None, h=6, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(den)
        blur = cv2.GaussianBlur(clahe, (0, 0), 1.0)
        sharp = cv2.addWeighted(clahe, 1.6, blur, -0.6, 0)

        rgb = cv2.cvtColor(sharp, cv2.COLOR_GRAY2RGB)

        pil_img = Image.fromarray(rgb)

        meta = {
            "height": int(img_bgr.shape[0]),
            "width": int(img_bgr.shape[1]),
            "relacion": float(relacion),
        }
        return pil_img, meta

    @torch.inference_mode()
    def _infer(self, pil_img: Image.Image) -> Tuple[str, float]:
        """
        Retorna (texto, ocr_confidence[0-1]).
        Heurística de confianza basada en la probabilidad media de tokens generados.
        """
        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
        gen = self.model.generate(
            **inputs,
            max_length=16,
            num_beams=self.num_beams,
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True,
        )

        text = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)[0]
        text = text.strip()


        try:
            scores = gen.scores
            seq = gen.sequences[0]
            considered_tokens = seq[-len(scores):]
            probs = []
            for step_idx, step_scores in enumerate(scores):
                # step_scores: (1, vocab_size)
                token_id = int(considered_tokens[step_idx].item())
                p = torch.softmax(step_scores[0], dim=-1)[token_id].item()
                probs.append(p)
            ocr_conf = float(np.mean(probs)) if probs else 0.0
        except Exception:
            ocr_conf = 0.0

        return text, ocr_conf

    _RE_MERCOSUR = re.compile(r"^[A-Z]{2}[0-9]{3}[A-Z]{2}$")
    _RE_ANTIGUA = re.compile(r"^[A-Z]{3}[0-9]{3}$")

    _DIGIT_FOR_LETTER = {
        "O": "0", "Q": "0", "D": "0",
        "I": "1", "L": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "G": "6",
    }

    _LETTER_FOR_DIGIT = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B",
    }

    @staticmethod
    def _apply_corrections(raw: str, pattern: str) -> Tuple[str, List[str], int]:
        """
        Corrige caracteres por posiciones según patrón:
        pattern = 'LLNNNLL' (Mercosur) o 'LLLNNN' (Antigua)
        Retorna: (texto_corregido, lista_cambios, n_cambios)
        """
        s = re.sub(r"[^A-Za-z0-9]", "", raw.upper())
        out = []
        changes = []
        n_changes = 0
        pos_map = []
        if pattern == "LLNNNLL":
            pos_map = ["L", "L", "N", "N", "N", "L", "L"]
        elif pattern == "LLLNNN":
            pos_map = ["L", "L", "L", "N", "N", "N"]
        else:
            pos_map = []

        for i, ch in enumerate(s[:len(pos_map)]):
            expect = pos_map[i]
            if expect == "L":
                if ch.isalpha():
                    out.append(ch)
                else:
                    new_ch = ArgentinaPlateOCREngine._LETTER_FOR_DIGIT.get(ch, "A")
                    out.append(new_ch)
                    changes.append(f"Pos {i+1}: '{ch}'→'{new_ch}' (esperada letra)")
                    n_changes += 1
            else:
                if ch.isdigit():
                    out.append(ch)
                else:
                    new_ch = ArgentinaPlateOCREngine._DIGIT_FOR_LETTER.get(ch, "0")
                    out.append(new_ch)
                    changes.append(f"Pos {i+1}: '{ch}'→'{new_ch}' (esperado número)")
                    n_changes += 1

        corrected = "".join(out)
        return corrected, changes, n_changes

    def _validate_and_correct(self, raw_ocr: str) -> Dict[str, Any]:
        raw = re.sub(r"[^A-Za-z0-9]", "", raw_ocr.upper())

        cands = []
        for pattern, name in [("LLNNNLL", "mercosur"), ("LLLNNN", "antigua")]:
            corrected, changes, n_changes = self._apply_corrections(raw, pattern)
            if pattern == "LLNNNLL":
                valid = bool(self._RE_MERCOSUR.fullmatch(corrected))
            else:
                valid = bool(self._RE_ANTIGUA.fullmatch(corrected))

            corr_conf = max(0.3, 1.0 - 0.1 * n_changes)

            cands.append({
                "pattern": name,
                "text": corrected,
                "valid": valid,
                "changes": changes,
                "corr_conf": corr_conf,
                "n_changes": n_changes,
            })

        cands.sort(key=lambda c: (c["valid"], c["corr_conf"], -c["n_changes"]), reverse=True)
        best = cands[0]

        return {
            "is_valid_argentina": bool(best["valid"]),
            "pattern_type": best["pattern"],
            "value": best["text"],
            "corrections_applied": best["changes"],
            "correction_confidence": float(best["corr_conf"]),
        }

    def run(self, img_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Retorna dict con forma:
        {
          "value":       "AB123CD",
          "confianza":   0.892,
          "size": {"height": H, "width": W, "relacion": 0.83},
          "validation": {
             "is_valid_argentina": true,
             "pattern_type": "mercosur"|"antigua",
             "raw_ocr": "AB1Z3CD",
             "corrections_applied": [...],
             "ocr_confidence": 0.756,
             "correction_confidence": 0.889
          }
        }
        """
        pil, meta = self._preprocess(img_bgr)
        text, ocr_conf = self._infer(pil)
        val = self._validate_and_correct(text)

        final_conf = float(np.clip(0.7 * ocr_conf + 0.3 * val["correction_confidence"], 0.0, 1.0))

        return {
            "value": val["value"],
            "confianza": final_conf,
            "size": {
                "height": meta["height"],
                "width": meta["width"],
                "relacion": meta["relacion"],
            },
            "validation": {
                "is_valid_argentina": val["is_valid_argentina"],
                "pattern_type": val["pattern_type"],
                "raw_ocr": text,
                "corrections_applied": val["corrections_applied"],
                "ocr_confidence": ocr_conf,
                "correction_confidence": val["correction_confidence"],
            },
        }
