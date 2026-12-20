from prometheus_client import Counter, Histogram, generate_latest

REQUEST_COUNT = Counter(
    "prediction_request_total",
    "Total prediction requests"
)

ERROR_COUNT = Counter(
    "prediction_errors_total",
    "Total prediction errors"
)

PREDICTION_COUNT = Counter(
    "predictions_total",
    "Predictions by result",
    ["result"]
)

LATENCY = Histogram(
    "prediction_latency_second",
    "Prediction latency"
)

def get_metrics():
    return generate_latest()