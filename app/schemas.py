# app/schemas.py - VERSIÓN CORREGIDA
from pydantic import BaseModel, Field, model_validator  
from typing import List, Literal, Optional
from datetime import datetime

class JobCreateOptions(BaseModel):
    frame_stride: Optional[int] = Field(None, ge=1, description="Frames a analizar por segundo")
    min_event_gap_seconds: Optional[float] = Field(None, ge=0.1, description="Gap mínimo entre eventos")
    save_image_frame: Optional[bool] = None
    save_image_license_plate: Optional[bool] = None
    save_image_vehicle: Optional[bool] = None

class VideoInput(BaseModel):
    path: str = Field(..., description="Ruta absoluta al archivo de video")
    start_time: datetime = Field(..., description="Timestamp de inicio del video")
    
class JobsCreateRequest(BaseModel):
    videos: List[VideoInput] = Field(..., min_items=1, description="Lista de videos a procesar")
    options: Optional[JobCreateOptions] = None

class JobSummary(BaseModel):
    id: str
    status: Literal["queued","running","completed","failed","canceled","expired"]
    progress: float = Field(..., ge=0.0, le=1.0)
    created_at: str
    # CORREGIDO: Campos opcionales
    started_at: Optional[str] = None
    ended_at: Optional[str] = None

class DetectionBox(BaseModel):
    x1: int = Field(..., ge=0)
    y1: int = Field(..., ge=0) 
    x2: int = Field(..., ge=0)
    y2: int = Field(..., ge=0)
    conf: float = Field(..., ge=0.0, le=1.0)
    
class Size(BaseModel):
    height: int = Field(..., ge=0)   
    width: int = Field(..., ge=0)

class OCR(BaseModel):
    conf: float = Field(..., ge=0.0, le=1.0)
    value: str = Field(default="")
    size: Size

class ImageInfo(BaseModel):
    enable: bool
    path: Optional[str] = None
    format: Optional[str] = None
    
    @model_validator(mode="after")
    def validate_path_when_enabled(self):
        if self.enable and not self.path:
            # CORREGIDO: Permitir que esté habilitado pero sin path si falló
            pass
        return self

class TruckEvent(BaseModel):
    event_id: int = Field(..., ge=1)
    start_time: datetime
    end_time: datetime
    duration_sec: float = Field(..., ge=0.0)
    max_conf: float = Field(..., ge=0.0, le=1.0)
    boxes_sample: List[DetectionBox] = Field(default_factory=list)
    ocr: OCR
    image_license_plate: ImageInfo
    image_vehicle: ImageInfo
    image_frame: ImageInfo

class JobDetections(BaseModel):
    id: str
    video_path: str
    duration_sec: float = Field(..., ge=0.0)
    start_time: datetime
    end_time: datetime
    events: Optional[int] = None
    truck_events: List[TruckEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def set_events(self):
        if self.events is None:
            self.events = len(self.truck_events or [])
        return self
    
    @model_validator(mode="after") 
    def validate_times(self):
        if self.start_time >= self.end_time:
            raise ValueError("start_time must be before end_time")
        return self