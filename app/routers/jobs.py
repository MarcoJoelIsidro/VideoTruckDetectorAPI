from datetime import datetime, timezone
import time
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from loguru import logger
from ..db import SessionLocal, get_db
from ..deps import auth
from ..services import job_service
from ..models import Job, JobStatus
from ..schemas import JobsCreateRequest, JobSummary
from pydantic import BaseModel, Field

class CancelJobRequest(BaseModel):
    purge_when_canceled: bool = Field(False, description="Si True, purga el job cuando pase a 'canceled'")
    timeout_seconds: int = Field(3600, ge=1, description="Tiempo máx. esperando antes de purgar")

router = APIRouter(prefix="/jobs", tags=["jobs"], dependencies=[Depends(auth)])

# ---------- helpers de purga en background ----------

def _wait_and_purge_ids(job_ids: list[str], timeout_seconds: int = 3600, poll_seconds: float = 1.0):
    """Espera a que los job_ids pasen a 'canceled' y los borra. Sale por timeout si no llegan."""
    if not job_ids:
        return
    pending = set(job_ids)
    deadline = time.time() + max(1, timeout_seconds)

    with SessionLocal() as db:
        while pending and time.time() < deadline:
            # Traemos status actuales solo de los que siguen pendientes
            rows = db.query(Job.id, Job.status).filter(Job.id.in_(pending)).all()
            to_delete = [jid for jid, st in rows if st == JobStatus.canceled]
            if to_delete:
                # borrado en bloque
                db.query(Job).filter(Job.id.in_(to_delete)).delete(synchronize_session=False)
                db.commit()
                for jid in to_delete:
                    pending.discard(jid)
                logger.info("Purged {} canceled jobs: {}", len(to_delete), to_delete)
            if not pending:
                break
            time.sleep(poll_seconds)

        if pending:
            logger.warning("Purge timeout waiting for jobs to cancel: {}", list(pending))

# ---------- endpoints ----------

@router.post("", status_code=202)
def submit_jobs(payload: JobsCreateRequest, db: Session = Depends(get_db)):
    opts = payload.options.model_dump() if payload.options else {}
    ids, errors = job_service.create_jobs(
        db, [v.model_dump() for v in payload.videos], opts
    )
    return {"accepted": len(ids), "job_ids": ids, "errors": errors}

@router.get("")
def list_jobs(db: Session = Depends(get_db)):
    jobs = job_service.list_jobs(db)
    out = []
    for j in jobs:
        out.append(JobSummary(
            id=j.id,
            status=j.status,
            progress=j.progress,
            created_at=(j.created_at.isoformat() if j.created_at else ""),
            started_at=(j.started_at.isoformat() if j.started_at else ""),
            ended_at=(j.ended_at.isoformat() if j.ended_at else "")
        ).model_dump())
    return out

@router.get("/{job_id}")
def get_status(job_id: str, db: Session = Depends(get_db)):
    j = job_service.get_job(db, job_id)
    if not j:
        raise HTTPException(404, "job not found")
    return {"id": j.id, "status": j.status, "progress": j.progress, "created_at": j.created_at, "started_at": j.started_at, "ended_at": j.ended_at}

@router.delete("")
def cancel_all_jobs(
    payload: Optional[CancelJobRequest] = None,  # Hacer el payload opcional
    db: Session = Depends(get_db),
    bg: BackgroundTasks = None
):
    # Si no se envía payload, usar valores por defecto
    if payload is None:
        payload = CancelJobRequest()
        
    queued_jobs = db.query(Job).filter(Job.status == JobStatus.queued).all()
    running_jobs = db.query(Job).filter(Job.status == JobStatus.running).all()
    failed_jobs = db.query(Job).filter(Job.status == JobStatus.failed).all()

    # Si purge_when_canceled=True, también incluir jobs ya canceled
    already_canceled_jobs = []
    if payload.purge_when_canceled:
        already_canceled_jobs = db.query(Job).filter(Job.status == JobStatus.canceled).all()

    for j in failed_jobs:
        j.status = JobStatus.canceled
        j.progress = 0.0
        j.ended_at = datetime.now(timezone.utc)

    for j in queued_jobs:
        j.status = JobStatus.canceled
        j.progress = 0.0
        j.ended_at = datetime.now(timezone.utc)

    for j in running_jobs:
        j.cancel_requested = True

    db.commit()

    affected_ids = [j.id for j in queued_jobs] + [j.id for j in running_jobs] + [j.id for j in failed_jobs]

    purge_ids = affected_ids.copy()
    if payload.purge_when_canceled and already_canceled_jobs:
        purge_ids.extend([j.id for j in already_canceled_jobs])

    logger.warning("Cancel requested for {} jobs ({} queued → canceled, {} running → cancel_requested, {} already canceled)",
                   len(affected_ids), len(queued_jobs), len(running_jobs), len(already_canceled_jobs))

    # Programar purge si es necesario
    if payload.purge_when_canceled and purge_ids and bg is not None:
        bg.add_task(_wait_and_purge_ids, purge_ids, payload.timeout_seconds, 1.0)

    return {
        "accepted": len(affected_ids),
        "queued_canceled": len(queued_jobs),
        "failed_canceled": len(failed_jobs),
        "running_marked": len(running_jobs),
        "already_canceled": len(already_canceled_jobs),
        "purge_scheduled": bool(payload.purge_when_canceled and purge_ids),
        "total_to_purge": len(purge_ids) if payload.purge_when_canceled else 0
    }

@router.delete("/{job_id}")
def cancel_job(
    job_id: str,
    payload: Optional[CancelJobRequest] = None,  # Hacer payload opcional
    db: Session = Depends(get_db),
    bg: BackgroundTasks = None
):
    # Si no se envía payload, usar valores por defecto
    if payload is None:
        payload = CancelJobRequest()
    
    j = job_service.get_job(db, job_id)
    if not j:
        raise HTTPException(404, "job not found")

    # Jobs terminados no se pueden cancelar
    if j.status in (JobStatus.completed, JobStatus.failed):
        return {
            "canceled": False, 
            "status": j.status, 
            "purge_scheduled": False,
            "message": "Job already completed/failed"
        }

    # Job ya cancelado - solo programar purge si se solicita
    if j.status == JobStatus.canceled:
        purge_scheduled = False
        if payload.purge_when_canceled and bg is not None:
            bg.add_task(_wait_and_purge_ids, [job_id], payload.timeout_seconds, 1.0)
            purge_scheduled = True
        
        return {
            "canceled": False, 
            "status": j.status, 
            "purge_scheduled": purge_scheduled,
            "message": "Job was already canceled"
        }

    # Cancelar según el estado actual
    original_status = j.status
    if j.status == JobStatus.queued or j.status == JobStatus.failed:
        j.status = JobStatus.canceled
        j.progress = 0.0
        j.ended_at = datetime.now(timezone.utc)
    elif j.status == JobStatus.running:
        j.cancel_requested = True

    db.commit()
    logger.warning("Cancel requested for job {} (was: {})", j.id, original_status)

    # Programar purge si se solicita
    purge_scheduled = False
    if payload.purge_when_canceled and bg is not None:
        bg.add_task(_wait_and_purge_ids, [job_id], payload.timeout_seconds, 1.0)
        purge_scheduled = True

    return {
        "canceled": True, 
        "status": j.status, 
        "purge_scheduled": purge_scheduled,
        "previous_status": original_status
    }