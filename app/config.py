from typing import List
from pydantic_settings import BaseSettings  # en Pydantic v2

class Settings(BaseSettings):
    secret_key: str = "change_me"
    master_api_key: str = "change_me"
    access_token_expire_minutes: int = 1440
    db_url: str = "sqlite:///./data/app.db"
    
    frame_stride: int = 3
    min_event_gap_seconds: float = 2.0
    save_image_frame: bool = True
    save_image_license_plate: bool = True
    save_image_vehicle: bool = True
    result_ttl_seconds: int = 3600
    
    images_dir: str = ".//images"
    
    batch_size_vehicle: int = 16
    batch_size_plate: int = 16 

    model_vehicle: str = "models/yolo11s.pt" #"models/yolov8s.pt"
    model_vehicle_class: List[int] = [7] 
    model_license: str = "models/license-plate-v11.pt"
    model_license_class: List[int] = [0]
    
    conf_vehicle: float = 0.93
    conf_plate: float = 0.4
    
    vehicle_min_w: int = 200
    vehicle_min_h: int = 150
    plate_min_w: int = 0
    plate_min_h: int = 0
    
    vehicle_pad_pct: float = 0.15
    plate_pad_pct: float = 0.10
    refine_window_frames: int = 6
    score_w_conf: float = 0.7
    score_w_area: float = 0.1
    score_w_border: float = 0.2
    border_margin_px: int = 8
    min_detections: int = 2
    
    trocr_model: str = "./models/trocr-large"
    plate_target_width: int = 240
    plate_max_upscale: int = 8
    trocr_num_beams: int = 8

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()