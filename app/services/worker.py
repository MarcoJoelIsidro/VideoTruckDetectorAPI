import threading, time, uuid
from datetime import datetime, timezone
from loguru import logger
from ..db import SessionLocal
from ..models import Job, JobStatus
from ..config import settings
from ..inference.yolo_engine import YoloTruckPipeline

def to_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(int(x))
    s = str(x).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise ValueError(f"Valor no booleano convertible: {x!r}")

def pick_cast(opts, key, default, caster):
    v = opts.get(key)
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return default
    try:
        return caster(v)
    except (TypeError, ValueError) as e:
        logger.warning("Error casting option {}={} to {}: {}. Using default={}", 
                      key, v, caster.__name__, e, default)
        return default

class JobWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._stop_event = threading.Event()
        self.pipeline = None

    def init_pipeline(self):
        if self.pipeline is None:
            logger.info("Initializing detection pipeline")
            self.pipeline = YoloTruckPipeline()

    def run(self):
        try:
            self.init_pipeline()
        except Exception as e:
            logger.exception("Failed to initialize pipeline: {}", e)
            return

        while not self._stop_event.is_set():
            with SessionLocal() as db:
                job = (
                    db.query(Job)
                      .filter(Job.status==JobStatus.queued)
                      .order_by(Job.created_at.asc())
                      .first()
                )
                if not job:
                    time.sleep(0.5)
                    continue

                job.status = JobStatus.running
                job.started_at = datetime.now(timezone.utc)
                job.progress = 0.0
                db.commit()
                logger.info("Started job {} for {}", job.id, job.video_path)

                try:
                    def progress_cb(p):
                        job.progress = float(p)
                        try:
                            db.commit()
                        except Exception as e:
                            db.rollback()
                            logger.exception("Commit failed updating progress for job {}: {}", job.id, e)
                        
                        db.refresh(job)
                        if job.cancel_requested or self._stop_event.is_set():
                            raise KeyboardInterrupt("Cancel requested")

                    opts = job.options or {}

                    save_frame   = pick_cast(opts, "save_image_frame",         settings.save_image_frame,         to_bool)
                    save_lp      = pick_cast(opts, "save_image_license_plate", settings.save_image_license_plate, to_bool)
                    save_vehicle = pick_cast(opts, "save_image_vehicle",       settings.save_image_vehicle,       to_bool)

                    frame_stride = pick_cast(opts, "frame_stride",             settings.frame_stride,             int)
                    min_gap_s    = pick_cast(opts, "min_event_gap_seconds",    settings.min_event_gap_seconds,    float)

                    video_start_time = job.video_start_time
                    if video_start_time is None:
                        raise ValueError(f"Job {job.id} missing video_start_time")

                    res = self.pipeline.run_video(
                        job_id=job.id,
                        path=job.video_path,
                        video_start_time=video_start_time,
                        frame_stride=frame_stride,
                        min_gap_s=min_gap_s,
                        save_frame=save_frame,
                        save_lp=save_lp,
                        save_vehicle=save_vehicle,
                        progress_cb=progress_cb,
                    )
                    
                    job.result = {
                        "id": job.id,
                        "video_path": job.video_path,
                        "duration_sec": res["duration_sec"],
                        "start_time": res["start_time"],
                        "end_time": res["end_time"],
                        "events": len(res["truck_events"]),
                        "truck_events": res["truck_events"]
                    }
                    job.status = JobStatus.completed
                    job.ended_at = datetime.now(timezone.utc)
                    job.progress = 1.0
                    db.commit()
                    logger.info("Completed job {} with {} events", job.id, len(res["truck_events"]))
                    
                except KeyboardInterrupt:
                    job.status = JobStatus.canceled
                    job.ended_at = datetime.now(timezone.utc)
                    db.commit()
                    logger.warning("Canceled job {}", job.id)
                    
                except Exception as e:
                    db.rollback()
                    job.status = JobStatus.failed
                    job.error = str(e)
                    job.ended_at = datetime.now(timezone.utc)
                    try:
                        db.commit()
                        logger.exception("Failed job {}: {}", job.id, e)
                    except Exception as e2:
                        logger.exception("Error committing failure state for job {}: {}", job.id, e2)

    def stop(self):
        self._stop_event.set()

def new_job_id():
    return "J-" + datetime.now(timezone.utc).strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:4].upper()