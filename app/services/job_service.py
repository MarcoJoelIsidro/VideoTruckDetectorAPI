# app/services/job_service.py
import os
from sqlalchemy.orm import Session
from loguru import logger
from ..models import Job, JobStatus
from .worker import new_job_id

VALID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".m4v"}

def create_jobs(db: Session, videos: list[dict], options: dict | None) -> tuple[list[str], list[dict]]:
    """
    videos: [{"path": "...", "start_time": "2025-08-16T12:34:56Z"}, ...]
    """
    ids, errors = [], []
    for v in videos:
        path = (v.get("path") or "").strip()
        start_time = v.get("start_time")
        if not path or not start_time:
            errors.append({"path": path, "error": "path and start_time are required"})
            continue

        abspath = os.path.abspath(path)
        if not os.path.isfile(abspath):
            errors.append({"path": path, "error": "file not found"})
            continue
        ext = os.path.splitext(abspath)[1].lower()
        if ext not in VALID_EXTS:
            errors.append({"path": path, "error": f"unsupported extension {ext}"})
            continue

        jid = new_job_id()
        job = Job(
            id=jid,
            video_path=abspath,
            video_start_time=start_time,        # <-- guardamos el start_time del video
            status=JobStatus.queued,
            options=options or {}
        )
        db.add(job); ids.append(jid)
        logger.info("Queued job {} for {} (start_time={})", jid, abspath, start_time)
    db.commit()
    return ids, errors

def list_jobs(db: Session):
    return db.query(Job).order_by(Job.created_at.desc()).all()

def get_job(db: Session, job_id: str) -> Job | None:
    return db.query(Job).filter(Job.id==job_id).first()

def consume_result(db: Session, job: Job):
    """
    Devuelve el resultado final y elimina definitivamente el job de la base.
    """
    if job.status != JobStatus.completed:
        raise RuntimeError(f"Job {job.id} is not completed (status={job.status})")

    out = job.result
    job_id = job.id

    try:
        db.delete(job)
        db.commit()
    except Exception as e:
        db.rollback()
        logger.exception("Failed deleting job {}: {}", job_id, e)
        raise

    return out

