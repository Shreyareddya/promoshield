"""Unified local web server for PromoShield React Dashboard + Live FastAPI Backend."""

import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.live_router import live_router

DIST_DIR = ROOT / "frontend" / "dist"

app = FastAPI(title="PromoShield Web Dashboard", version="2.0.0-Live")
app.include_router(live_router, prefix="/api")

assets_dir = DIST_DIR / "assets"
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    candidate = DIST_DIR / full_path
    if full_path and candidate.exists() and candidate.is_file():
        return FileResponse(str(candidate))
    return FileResponse(str(DIST_DIR / "index.html"))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5173, log_level="info")
