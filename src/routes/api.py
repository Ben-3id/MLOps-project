import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

logger = logging.getLogger("uvicorn")
MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "dumps"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "best_model.json"


def load_local_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not MODEL_METADATA_PATH.is_file():
        raise FileNotFoundError(f"Model metadata not found: {MODEL_METADATA_PATH}")

    with MODEL_METADATA_PATH.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    model_name = metadata.get("model_name")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Model metadata does not contain a valid model_name.")

    return joblib.load(MODEL_PATH), model_name


class CustomerInput(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    balance: int
    housing: str
    loan: str
    contact: str
    day: int
    month: str
    duration: int
    campaign: int
    pdays: int
    previous: int
    poutcome: str


api_route = APIRouter()


@api_route.get("/")
def welcome():
    return {"message": "Bank Marketing prediction API"}


@api_route.get("/health")
def health(req: Request):
    return {
        "model_loaded": req.app.model is not None,
        "preprocessor_loaded": req.app.processor is not None,
        "model_name": req.app.model_name if req.app.model is not None else None,
    }


@api_route.post("/predict")
def predict(input: CustomerInput, req: Request):
    if req.app.model is None or req.app.processor is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "The trained model and preprocessor are not available. "
                "Run the training pipeline first."
            ),
        )

    df = pd.DataFrame([input.model_dump()])
    example = req.app.processor.transform(df)
    prediction = req.app.model.predict(example)
    response = {"prediction": prediction.tolist()[0]}

    if hasattr(req.app.model, "predict_proba"):
        probabilities = req.app.model.predict_proba(example)[0]
        classes = list(req.app.model.classes_)
        if 1 not in classes:
            raise HTTPException(
                status_code=500,
                detail="The loaded classifier does not contain the positive class.",
            )
        response["probability"] = float(probabilities[classes.index(1)])

    return response


@api_route.post("/get-model")
def get_model(req: Request):
    try:
        model, model_name = load_local_model()
        req.app.model = model
        req.app.model_name = model_name
        return {"message": "Model loaded", "model_name": model_name}
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        logger.exception("Could not load the local model from %s", MODEL_PATH)
        raise HTTPException(
            status_code=503,
            detail="Could not load the trained model from the dumps folder.",
        ) from exc
