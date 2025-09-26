# app/routers/health.py
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
import torch, psutil

from ..db import get_db
from ..models import Job, JobStatus

router = APIRouter(tags=["health"])

@router.get("/health")
def health(db: Session = Depends(get_db)):
    cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda else None
    vram = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024) if cuda else None

    rows = (
        db.query(Job.status, func.count(Job.id))
          .group_by(Job.status)
          .all()
    )

    counts = {s.value: 0 for s in JobStatus}
    for status_enum, cnt in rows:
        counts[status_enum.value] = int(cnt)

    total = sum(counts.values())

    return {
        "status": "ok",
        "torch_cuda": cuda,
        "device": "cuda:0" if cuda else "cpu",
        "gpu_name": gpu_name,
        "vram_total_mb": vram,
        "cpu_count": psutil.cpu_count(),
        "jobs": counts, 
        "jobs_total": total
    }
