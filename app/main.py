# app/main.py
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from .db import engine, Base, SessionLocal
from .routers import auth as auth_router, jobs as jobs_router, health as health_router, detections as detections_router
from .services.worker import JobWorker
from .logging_conf import init_logging
from .models import Job, JobStatus
from loguru import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        init_logging()

        Base.metadata.create_all(bind=engine)

        with SessionLocal() as db:
            try:
                n = (
                    db.query(Job)
                      .filter(Job.status == JobStatus.running)
                      .update(
                          {
                              Job.status: JobStatus.queued,
                              Job.progress: 0.0,
                              Job.started_at: None,
                              Job.ended_at: None,
                              Job.error: None,
                              Job.cancel_requested: False,
                          },
                          synchronize_session=False,
                      )
                )
                db.commit()
                if n:
                    logger.warning(
                        "Startup recovery: re-queued {} jobs that were left in 'running'", n
                    )
            except Exception as e:
                db.rollback()
                logger.exception("Startup recovery failed: {}", e)

        worker = JobWorker()
        app.state.worker = worker 
        worker.start()
        logger.info("Worker thread started")
    except Exception as e:
        logger.exception("Failed during startup: {}", e)
    try:
        yield
    finally:
        try:
            worker = getattr(app.state, "worker", None)
            if worker and worker.is_alive():
                worker.stop()
                worker.join(timeout=10)
                logger.info("Worker thread stopped")
        except Exception as e:
            logger.exception("Error stopping worker: {}", e)


app = FastAPI(title="Video Truck Detector API", version="0.1.0", lifespan=lifespan)

# Routers
app.include_router(auth_router.router)
app.include_router(jobs_router.router)
app.include_router(detections_router.router)
app.include_router(health_router.router)

# ---- Global error handlers ----
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    logger.warning("HTTP {} at {}: {}", exc.status_code, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status_code": exc.status_code}
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning("Validation error at {}: {}", request.url.path, exc.errors())
    return JSONResponse(
        status_code=422,
        content={"error": "validation error", "details": exc.errors()}
    )

# ---- Middleware para excepciones no controladas (500) ----
@app.middleware("http")
async def errors_middleware(request: Request, call_next):
    try:
        response = await call_next(request)
        return response
    except Exception as e:
        logger.exception("Unhandled error at {}: {}", request.url.path, e)
        return JSONResponse(status_code=500, content={"error": "internal server error"})
