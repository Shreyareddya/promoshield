"""FastAPI Application Entrypoint for PromoShield."""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.live_router import live_router
from src.api.mock_router import mock_router
from src.config import settings

app = FastAPI(
    title=settings.project.name,
    version=settings.project.version,
    description="Agentic AI Platform for Promotion Abuse Detection using Behavioral and Graph Intelligence.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

USE_MOCKS = os.getenv("VITE_USE_MOCKS", "false").lower() == "true"

if USE_MOCKS:
    app.include_router(mock_router)
    app.include_router(mock_router, prefix="/api/v1")
else:
    app.include_router(live_router)
    app.include_router(live_router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "message": "PromoShield API is running.",
        "mode": "mock" if USE_MOCKS else "live",
        "docs": "/docs",
        "openapi": "/openapi.json",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=settings.api.host, port=settings.api.port, reload=True)
