from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.common.config import PROJECT_ROOT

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

app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "AI-Powered Contract Intelligence API is running"
    }


_frontend_dir = PROJECT_ROOT / "frontend"
if _frontend_dir.exists():
    app.mount("/ui", StaticFiles(directory=_frontend_dir, html=True), name="frontend")