import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.logging_config import configure_logging
from src.api.routes import router
from src.common.config import PROJECT_ROOT

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI-Powered Contract Intelligence API",
    description="""
REST API for Legal Contract Intelligence.

Features:
- Upload Contract
- Clause Classification
- Semantic Search
- Metadata Extraction
- Health Monitoring
""",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local/dev-only project; tighten before any real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "[%s] %s %s -> %d (%.1f ms)",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "AI-Powered Contract Intelligence API is running"
    }


_frontend_dir = PROJECT_ROOT / "frontend"
if _frontend_dir.exists():
    app.mount("/ui", StaticFiles(directory=_frontend_dir, html=True), name="frontend")