
# 📄 README Actualizado

## Video Truck Detector API — Documentación (v0.2.0)

API REST para **procesar videos locales** y detectar **camiones y sus patentes**.  
El procesamiento es **asíncrono**: cada video se encola como un *job* y un *worker* lo procesa secuencialmente en GPU.

> **Stack**: FastAPI, SQLAlchemy (SQLite), Loguru, PyTorch, Ultralytics YOLOv8/YOLO11, TrOCR (Hugging Face).  
> **Requisitos de GPU**: NVIDIA RTX 3060 12 GB (1 worker = 1 GPU).  
> **Autenticación**: JWT diario emitido vía `/auth/token`.  
> **Versionado**: v0.2.0

## 🔑 Autenticación

1. Solicita un **token diario**:

```http
POST /auth/token
{
  "master_key": "TU_MASTER_API_KEY"
}
```

2. Usa el token:

```http
Authorization: Bearer <TOKEN>
```

- Expira **al final del día UTC**.
- Endpoints públicos: `/auth/token`, `/health`.  
- Todo `/jobs/**` y `/detections/**` requiere token.

## 📦 Estados de un Job

| Estado       | Descripción                                           |
|--------------|-------------------------------------------------------|
| `queued`     | En cola.                                              |
| `running`    | En proceso (GPU activa).                              |
| `completed`  | Procesado con éxito.                                  |
| `failed`     | Error de procesamiento.                               |
| `canceled`   | Cancelado (manual o por timeout).                     |
| `expired`    | Resultados eliminados tras TTL (`result_ttl_seconds`). --No implementado|

## 🧾 Endpoints

### 🔹 POST `/jobs`

Crear jobs a partir de rutas de video:

```json
{
  "videos": [
    {"path": "C:\\videos\\cam1.mp4", "start_time": "2025-08-15T21:59:59-03:00"}
  ],
  "options": {
    "frame_stride": 3,
    "min_event_gap_seconds": 2.0,
    "save_image_license_plate": true,
    "save_image_vehicle": true,
    "save_image_frame": true
  }
}
```

- Archivos deben existir y ser `.mp4, .avi, .mov, .mkv, .mpg, .mpeg, .m4v`.
- Respuesta:

```json
{
  "accepted": 1,
  "job_ids": ["J-20250815-1A2B"],
  "errors": []
}
```

---

### 🔹 GET `/jobs`

Lista jobs:

```json
[
  {
    "id": "J-20250815-1A2B",
    "status": "running",
    "progress": 0.42,
    "created_at": "...",
    "started_at": "...",
    "ended_at": null
  }
]
```

---

### 🔹 GET `/jobs/{job_id}`

Estado detallado de un job.

---

### 🔹 DELETE `/jobs/{job_id}`

Cancelar job individual.  
Si se pasa payload:

```json
{"purge_when_canceled": true, "timeout_seconds": 3600}
```

Se purga al confirmarse el estado `canceled`.

---

### 🔹 DELETE `/jobs`

Cancelar **todos los jobs** pendientes/ejecutando/fallidos con soporte de purga masiva.

---

### 🔹 GET `/detections`

Lista detecciones **de todos los jobs completados**.  

Parámetros:

- `consume=true|false`: marcar resultados como consumidos o mantenerlos.
- `limit`: máximo de resultados (1-1000).

### 🔹 GET `/detections/{job_id}`

Obtiene resultados **de un job específico**.  
Respuestas:

- `409`: job no completado.  
- `410`: resultados ya consumidos.

### 🔹 GET `/health`

Estado del sistema y GPU:

```json
{
  "status": "ok",
  "torch_cuda": true,
  "device": "cuda:0",
  "gpu_name": "NVIDIA GeForce RTX 3060",
  "vram_total_mb": 12288,
  "cpu_count": 16,
  "jobs": {"queued": 1, "running": 2, "completed": 3, ...},
  "jobs_total": 6
}
```

## 📂 Resultados de Detección

Cada evento de camión tiene:

```json
{
  "event_id": 1,
  "start_time": "...",
  "end_time": "...",
  "duration_sec": 120,
  "max_conf": 0.92,
  "max_score": 0.89,
  "cant_detections": 12,
  "boxes_sample": [{"x1": 502, "y1": 310, "x2": 870, "y2": 640, "conf": 0.90}],
  "ocr": {
    "value": "AA234AA",
    "confianza": 0.88,
    "size": {"height": 62, "width": 123},
    "validation": {
      "is_valid_argentina": true,
      "pattern_type": "mercosur",
      "raw_ocr": "AA234AA",
      "corrections_applied": [],
      "ocr_confidence": 0.76,
      "correction_confidence": 0.89
    }
  },
  "image_license_plate": {"enable": true, "path": "...", "format": "jpg"},
  "image_vehicle": {"enable": true, "path": "...", "format": "jpg"},
  "image_frame": {"enable": false, "path": null, "format": null}
}
```

## ⚙️ Variables de Configuración

Definidas en `config.py`:

| Parámetro | Default |
|-----------|---------|
| `frame_stride` | 3 |
| `min_event_gap_seconds` | 2.0 |
| `save_image_frame` | true |
| `save_image_license_plate` | true |
| `save_image_vehicle` | true |
| `result_ttl_seconds` | 3600 |
| `images_dir` | `.//images` |
| Modelos YOLO y TrOCR | Paths configurables |

Docs en: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🧩 Novedades v0.2.0

- OCR TrOCR con **validación y autocorrección** de patentes argentinas.
- Manejo robusto de cancelación y **purga en background**.
- Endpoint `/detections` agregado para listar múltiples resultados.
- Configuración centralizada en `config.py`.
- Precisión YOLOv8/YOLO11 con **fallback por batch dinámico**.
- Validaciones avanzadas en esquemas Pydantic.
- `/health` muestra conteo de jobs por estado.
