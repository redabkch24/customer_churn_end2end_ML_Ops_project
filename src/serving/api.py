from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from time import perf_counter
from fastapi.responses import Response

from src.serving.predict import predict
from monitoring.metrics import (
    REQUEST_COUNT,
    ERROR_COUNT,
    LATENCY,
    PREDICTION_COUNT,
    get_metrics
)


app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


class PredictionRequest(BaseModel):
    customer: dict
    threshold: float = 0.5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def make_prediction(request: PredictionRequest):

    start = perf_counter()
    REQUEST_COUNT.inc()

    try:
        result = predict(customer=request.customer, threshold=request.threshold)
        PREDICTION_COUNT.labels(
            result="churn" if result["prediction"] else "not_churn"
        ).inc()
        return result
    
    except ValueError as exc:
        ERROR_COUNT.inc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        ERROR_COUNT.inc()
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    finally:
        LATENCY.observe(perf_counter() - start)

@app.get("/metrics")
def metrics():
    return Response(
        get_metrics(),
        media_type="text/plain"
    )