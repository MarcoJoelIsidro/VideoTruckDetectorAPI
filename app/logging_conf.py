# app/logging_conf.py
import logging
import sys
from loguru import logger
from pathlib import Path

class InterceptHandler(logging.Handler):
    def emit(self, record):
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.opt(depth=6, exception=record.exc_info).log(level, record.getMessage())

def init_logging():
    # 1) Loguru sinks
    logger.remove()
    Path("logs").mkdir(parents=True, exist_ok=True)
    logger.add(sys.stdout, enqueue=True, backtrace=True, diagnose=False,
               format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | "
                      "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
                      "<level>{message}</level>")
    logger.add("logs/app_{time}.log", rotation="20 MB", retention="14 days", compression="zip",
               enqueue=True, backtrace=True, diagnose=False)

    # 2) Interceptar logging estándar SOLO en root
    #    (limpiamos por las dudas y dejamos un único handler)
    root = logging.getLogger()
    root.handlers = []
    root.setLevel(0)
    root.addHandler(InterceptHandler())

    # 3) Para que no duplique: que uvicorn/fastapi NO tengan sus propios handlers
    #    y DEJEN PROPAGAR al root.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        lg = logging.getLogger(name)
        lg.handlers = []       # sin handlers propios
        lg.propagate = True    # que suba al root (InterceptHandler)
