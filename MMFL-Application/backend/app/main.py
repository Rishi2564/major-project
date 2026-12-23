from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from .service import MMFLInference

engine = MMFLInference()

class PatientPayload(BaseModel):
    features: dict[str, float | None] = Field(..., description="All 193 processed MMFL feature values keyed by exact column name")

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        engine.ensure_available()
    except RuntimeError:
        pass
    yield

app = FastAPI(title="MMFL Alzheimer's Classification API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health():
    return {"status": "ok" if engine.loaded else "model_unavailable", "detail": engine.load_error}

@app.get("/api/model-info")
def model_info():
    return {"model": "MMFL", "classification_task": "AD_CN_SMCI", "classes": ["AD", "CN", "SMCI"], "accuracy": "90.59% ± 1.70%", "auc": "94.86% ± 1.91%", "metrics_note": "Historical reported 10-fold cross-validation metrics, not prediction confidence.", "schema": engine.schema(), "inference_note": "New patients are appended to the 988-node processed reference graph. Node-specific parameters are extended from original priors."}

@app.post("/api/predict")
def predict(payload: PatientPayload):
    try:
        return engine.predict(payload.features)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
