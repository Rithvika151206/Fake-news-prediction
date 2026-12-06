"""Starlette backend API and static file server for Fake News Detection."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
MODEL_DIR = PROJECT_ROOT / "model"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import history_store  # noqa: E402
from nlp_preprocess import preprocess_tokens  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fake_news_api")

MODEL_PATH = MODEL_DIR / "fake_news_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

STATE: Dict[str, Any] = {
    "model": None,
    "vectorizer": None,
    "feature_names": None,
    "metrics": None,
}


def load_artifacts() -> None:
    """Load trained ML model, TF-IDF vectorizer, and evaluation metrics."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        logger.warning("Trained model artifacts not found in %s. Run model/train_model.py first.", MODEL_DIR)
        return

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    STATE["model"] = model
    STATE["vectorizer"] = vectorizer
    STATE["feature_names"] = vectorizer.get_feature_names_out()

    if METRICS_PATH.exists():
        STATE["metrics"] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    logger.info("Loaded model (%s) and TF-IDF vectorizer (%d features).", type(model).__name__, len(STATE["feature_names"]))


@asynccontextmanager
async def lifespan(app: Starlette):
    history_store.init_db()
    load_artifacts()
    yield


def _extract_top_signals(model, feature_names: np.ndarray, tfidf_vector, top_k: int = 6) -> List[Dict[str, Any]]:
    """Compute real per-term contributions from TF-IDF values and Logistic Regression weights."""
    if not hasattr(model, "coef_"):
        return []

    classes = list(model.classes_)
    # Binary LogisticRegression coef_[0] corresponds to classes[1] (positive) vs classes[0] (negative)
    pos_class = str(classes[1]) if len(classes) > 1 else "REAL"
    neg_class = str(classes[0]) if len(classes) > 0 else "FAKE"

    coefs = model.coef_[0]
    row = tfidf_vector.tocoo()
    contributions = []
    for col_idx, tfidf_val in zip(row.col, row.data):
        score = float(tfidf_val * coefs[col_idx])
        if abs(score) < 1e-6:
            continue
        contributions.append(
            {
                "term": str(feature_names[col_idx]),
                "lean": pos_class if score > 0 else neg_class,
                "impact": round(abs(score), 4),
                "signed_score": round(score, 4),
            }
        )

    contributions.sort(key=lambda item: item["impact"], reverse=True)
    return contributions[:top_k]


def _build_explanation(
    prediction: str,
    confidence_pct: float,
    raw_word_count: int,
    token_count: int,
    matched_features: int,
    signals: List[Dict[str, Any]],
) -> str:
    """Create a grounded explanation describing how the trained model produced the result."""
    top_matching = [s["term"] for s in signals if s["lean"] == prediction][:3]
    terms_note = (
        f" Key terms influencing this {prediction} classification include {', '.join(repr(t) for t in top_matching)}."
        if top_matching
        else ""
    )

    short_note = (
        " Note: Short headlines contain fewer n-grams than full articles, so adding article body text improves reliability."
        if token_count < 8
        else ""
    )

    return (
        f"The NLP pipeline cleaned your {raw_word_count}-word input into {token_count} lemmatized tokens "
        f"and matched {matched_features} n-gram features in the 30,000-term TF-IDF vocabulary. "
        f"Using learned weights from 5,068 training articles, the Logistic Regression classifier "
        f"computed a {confidence_pct:.1f}% probability for {prediction}.{terms_note}{short_note}"
    )


async def health_check(request: Request) -> JSONResponse:
    model_loaded = STATE["model"] is not None and STATE["vectorizer"] is not None
    return JSONResponse(
        {
            "status": "ok" if model_loaded else "model_missing",
            "model_loaded": model_loaded,
            "model_name": "Logistic Regression" if model_loaded else None,
        }
    )


async def get_metrics(request: Request) -> JSONResponse:
    if STATE["metrics"] is None:
        return JSONResponse(
            {"error": "Model evaluation metrics are unavailable. Run model/train_model.py first."},
            status_code=503,
        )
    return JSONResponse(STATE["metrics"])


async def predict_news(request: Request) -> JSONResponse:
    if STATE["model"] is None or STATE["vectorizer"] is None:
        return JSONResponse(
            {"error": "The ML model is not loaded. Please train the model first by running model/train_model.py."},
            status_code=503,
        )

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)

    raw_text = payload.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return JSONResponse(
            {"error": "Please enter a news headline or article before clicking Check News."},
            status_code=400,
        )

    cleaned_raw = raw_text.strip()
    if len(cleaned_raw) > 50000:
        return JSONResponse(
            {"error": "Input text exceeds the 50,000-character limit. Please shorten the article."},
            status_code=400,
        )

    tokens = preprocess_tokens(cleaned_raw)
    if not tokens:
        return JSONResponse(
            {
                "error": "No meaningful English words remained after NLP preprocessing (URLs, punctuation, and stopwords are removed). Please enter a valid news headline or article."
            },
            status_code=400,
        )

    cleaned_text = " ".join(tokens)
    vectorizer = STATE["vectorizer"]
    model = STATE["model"]

    tfidf_vec = vectorizer.transform([cleaned_text])
    matched_features = int(tfidf_vec.nnz)
    if matched_features == 0:
        return JSONResponse(
            {
                "error": "None of the words matched the trained TF-IDF vocabulary. Please provide a longer or clearer English news excerpt."
            },
            status_code=400,
        )

    prediction = str(model.predict(tfidf_vec)[0])
    probabilities = model.predict_proba(tfidf_vec)[0]
    classes = [str(c) for c in model.classes_]
    prob_map = {cls: float(prob) for cls, prob in zip(classes, probabilities)}

    prob_real = round(prob_map.get("REAL", 0.0), 4)
    prob_fake = round(prob_map.get("FAKE", 0.0), 4)
    confidence = round(prob_map.get(prediction, 0.0), 4)

    signals = _extract_top_signals(model, STATE["feature_names"], tfidf_vec, top_k=6)
    raw_word_count = len(cleaned_raw.split())
    explanation = _build_explanation(
        prediction=prediction,
        confidence_pct=confidence * 100.0,
        raw_word_count=raw_word_count,
        token_count=len(tokens),
        matched_features=matched_features,
        signals=signals,
    )

    saved_record = history_store.add_record(
        full_text=cleaned_raw,
        prediction=prediction,
        confidence=confidence,
        prob_real=prob_real,
        prob_fake=prob_fake,
        word_count=raw_word_count,
        signals=signals,
    )

    return JSONResponse(
        {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": {
                "REAL": prob_real,
                "FAKE": prob_fake,
            },
            "supports_confidence": True,
            "explanation": explanation,
            "analysis": {
                "raw_word_count": raw_word_count,
                "processed_token_count": len(tokens),
                "matched_tfidf_features": matched_features,
                "short_input_notice": len(tokens) < 8,
            },
            "top_signals": signals,
            "history_entry": saved_record,
        }
    )


async def get_history(request: Request) -> JSONResponse:
    limit_param = request.query_params.get("limit", "50")
    try:
        limit = max(1, min(200, int(limit_param)))
    except ValueError:
        limit = 50
    return JSONResponse(history_store.list_records(limit=limit))


async def delete_history_item(request: Request) -> JSONResponse:
    raw_id = request.path_params.get("record_id", "")
    try:
        record_id = int(raw_id)
    except ValueError:
        return JSONResponse({"error": "Invalid history record ID."}, status_code=400)

    deleted = history_store.delete_record(record_id)
    if not deleted:
        return JSONResponse({"error": "History entry not found."}, status_code=404)
    return JSONResponse({"deleted": True, "id": record_id})


async def clear_history(request: Request) -> JSONResponse:
    removed = history_store.clear_records()
    return JSONResponse({"cleared": True, "removed_count": removed})


async def server_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse({"error": "An internal server error occurred while processing your request."}, status_code=500)


routes = [
    Route("/api/health", health_check, methods=["GET"]),
    Route("/api/metrics", get_metrics, methods=["GET"]),
    Route("/api/predict", predict_news, methods=["POST"]),
    Route("/api/history", get_history, methods=["GET"]),
    Route("/api/history", clear_history, methods=["DELETE"]),
    Route("/api/history/{record_id}", delete_history_item, methods=["DELETE"]),
    Mount("/", app=StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend"),
]

app = Starlette(
    debug=False,
    routes=routes,
    lifespan=lifespan,
    exception_handlers={500: server_error_handler},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
