from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from loguru import logger
from ..db import get_db
from ..deps import auth
from ..services import job_service
from ..models import Job, JobStatus
from typing import Optional

router = APIRouter(prefix="/detections", tags=["detections"], dependencies=[Depends(auth)])

@router.get("")
def get_all_detections(
    consume: bool = True, 
    limit: Optional[int] = Query(None, ge=1, le=1000, description="Límite de resultados"),
    db: Session = Depends(get_db)
):
    query = db.query(Job)
    
    query = query.filter(Job.status == JobStatus.completed)
    
    query = query.order_by(Job.ended_at.desc(), Job.created_at.desc())
    
    if limit:
        query = query.limit(limit)
    
    jobs = query.all()
    
    if not jobs:
        return {
            "total_jobs": 0,
            "jobs_processed": 0,
            "results": [],
            "consumed": consume
        }
    
    results = []
    jobs_processed = 0
    
    for job in jobs:
        try:
            if job.status == JobStatus.completed:
                if consume:
                    result = job_service.consume_result(db, job)
                else:
                    result = job.result
                
                if result: 
                    results.append(result)
                    jobs_processed += 1
                
        except Exception as e:
            logger.exception("Error procesando job {} en get_all_detections: {}", job.id, e)
            continue
    
    return {
        "total_jobs": len(jobs),
        "jobs_processed": jobs_processed,
        "results": results,
        "consumed": consume,
    }

@router.get("/{job_id}")
def get_detections(job_id: str, consume: bool = True, db: Session = Depends(get_db)):
    j = job_service.get_job(db, job_id)
    if not j:
        raise HTTPException(404, "job not found")
    if j.status != JobStatus.completed:
        raise HTTPException(status.HTTP_409_CONFLICT, "job not completed")
    return job_service.consume_result(db, j) if consume else j.result