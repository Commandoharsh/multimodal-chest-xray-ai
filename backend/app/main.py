from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routes.health import router as health_router
from backend.app.routes.prediction import router as prediction_router


app = FastAPI(
    title="Multimodal Chest X-ray AI",
    description="AI-assisted chest X-ray and radiology report analysis API",
    version="0.1.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Routes
# ============================================================

app.include_router(health_router)
app.include_router(prediction_router)


@app.get("/")
def root():
    return {
        "message": "Multimodal Chest X-ray AI API",
        "status": "running",
        "version": "0.1.0",
    }
