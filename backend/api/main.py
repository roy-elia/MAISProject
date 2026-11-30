"""
FastAPI backend for Reddit Year Prediction Web Demo.
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, TypeAdapter, ValidationError

# Add backend directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.predict import YearPredictor

app = FastAPI(
    title="Reddit Year Prediction API",
    description="API for predicting the year of Reddit comments using transformer models",
    version="1.0.0"
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
predictor: Optional[YearPredictor] = None

# /predict/batch limits. The free instance runs one inference at a time, so an
# unbounded batch could hold it for minutes. The model reads 256 tokens at most,
# so longer texts only cost tokenizer time.
MAX_BATCH_ITEMS = 10
MAX_TEXT_CHARS = 5000
# Worst case for a valid body: every character escaped as \uXXXX (6 bytes), plus JSON punctuation.
MAX_BATCH_BYTES = MAX_BATCH_ITEMS * (MAX_TEXT_CHARS * 6 + 4) + 2
_batch_texts = TypeAdapter(list[str])


class PredictionRequest(BaseModel):
    """Request model for prediction."""
    text: str
    task_type: Optional[str] = "classification"  # "classification" or "regression" - default to 2-bin classifier


class PredictionResponse(BaseModel):
    """Response model for prediction."""
    predicted_year: int
    predicted_year_range: Optional[str] = None  # For 2-bin classifier: "2008-2010" or "2020-2022"
    confidence: Optional[float] = None
    class_probabilities: Optional[dict] = None
    year_index: Optional[float] = None
    raw_prediction: Optional[float] = None


@app.on_event("startup")
async def load_model():
    """Load regression-only model on startup."""
    global predictor

    # The half-precision copy (about 250 MB) fits a 512 MB free instance;
    # the fp32 original next to it is about 500 MB and does not.
    model_path_regression = os.getenv(
        "MODEL_PATH_REGRESSION",
        "./backend/models/reddit_year_model_regressor_fp16"
    )

    if os.path.exists(model_path_regression):
        try:
            predictor = YearPredictor(
                model_path=model_path_regression,
                task_type="regression",
                start_year=2006,
                end_year=2024
            )
            print(f"✅ Loaded regression model from {model_path_regression}")
        except Exception as e:
            print(f"❌ Error loading regression model: {e}")
            predictor = None
    else:
        print(f"❌ Regression model NOT found at {model_path_regression}")
        predictor = None



@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Reddit Year Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Predict year for a comment",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": predictor is not None
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_year(request: PredictionRequest):
    """
    Predict the year for a Reddit comment.
    
    Args:
        request: Prediction request with text and optional task_type
    
    Returns:
        Prediction response with predicted year and metadata
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure a model is trained and available."
        )
    
    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )
    
    try:
        result = predictor.predict(request.text)
        
        return PredictionResponse(
            predicted_year=result["predicted_year"],
            predicted_year_range=result.get("predicted_year_range"),
            confidence=result.get("confidence"),
            class_probabilities=result.get("class_probabilities"),
            year_index=result.get("year_index"),
            raw_prediction=result.get("raw_prediction")
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


async def _read_body_capped(request: Request, limit: int) -> bytes:
    """Read the request body, stopping with 413 as soon as it passes the limit."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise HTTPException(status_code=413, detail=f"Request body over {limit} bytes")
    return bytes(body)


@app.post(
    "/predict/batch",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "array",
                        "items": {"type": "string", "maxLength": MAX_TEXT_CHARS},
                        "minItems": 1,
                        "maxItems": MAX_BATCH_ITEMS,
                    }
                }
            },
        }
    },
)
async def predict_batch(request: Request):
    """
    Predict years for up to MAX_BATCH_ITEMS comments.

    Body: a JSON list of comment texts, each at most MAX_TEXT_CHARS characters.

    Returns:
        List of prediction results
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    body = await _read_body_capped(request, MAX_BATCH_BYTES)
    try:
        texts = _batch_texts.validate_python(json.loads(body))
    except (ValueError, ValidationError):
        raise HTTPException(status_code=422, detail="Body must be a JSON list of strings")
    if not texts:
        raise HTTPException(status_code=422, detail="List cannot be empty")
    if len(texts) > MAX_BATCH_ITEMS:
        raise HTTPException(status_code=413, detail=f"At most {MAX_BATCH_ITEMS} texts per request")
    if any(len(t) > MAX_TEXT_CHARS for t in texts):
        raise HTTPException(status_code=413, detail=f"Each text must be at most {MAX_TEXT_CHARS} characters")
    if any(not t.strip() for t in texts):
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    try:
        # Inference blocks, so run it off the event loop, as FastAPI does for plain def routes.
        results = await run_in_threadpool(predictor.predict_batch, texts)
        return {"predictions": results}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

