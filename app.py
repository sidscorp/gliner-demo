import time
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from gliner import GLiNER
from gliner2 import GLiNER2

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

MODELS = {
    "gliner2-large": {
        "name": "GLiNER2 Large",
        "description": "Best accuracy (96% F1) — supports described labels — ~27s per query",
        "repo": "fastino/gliner2-large-v1",
        "backend": "gliner2",
        "supports_descriptions": True,
    },
    "gliner-large": {
        "name": "GLiNER v1 Large",
        "description": "Fast + accurate (73% F1) — ~16s per query",
        "repo": "urchade/gliner_large-v2.1",
        "backend": "pytorch",
        "supports_descriptions": False,
    },
}
DEFAULT_MODEL = "gliner-large"

loaded_models = {}


def get_model(model_id: str):
    if model_id not in MODELS:
        raise ValueError(f"Unknown model: {model_id}")
    if model_id not in loaded_models:
        cfg = MODELS[model_id]
        print(f"Loading {cfg['name']} ({cfg['repo']})...")
        if cfg["backend"] == "gliner2":
            loaded_models[model_id] = GLiNER2.from_pretrained(cfg["repo"])
        else:
            loaded_models[model_id] = GLiNER.from_pretrained(cfg["repo"])
        print(f"  {cfg['name']} loaded.")
    return loaded_models[model_id]


class PredictRequest(BaseModel):
    text: str
    labels: list[str]
    threshold: float = 0.5
    model: str = DEFAULT_MODEL
    descriptions: Optional[dict[str, str]] = None


@app.on_event("startup")
async def startup():
    for model_id in MODELS:
        get_model(model_id)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/models")
async def list_models():
    return {
        "models": [
            {"id": mid, "name": cfg["name"], "description": cfg["description"],
             "backend": cfg["backend"],
             "supports_descriptions": cfg["supports_descriptions"]}
            for mid, cfg in MODELS.items()
        ],
        "default": DEFAULT_MODEL,
    }


@app.post("/predict")
async def predict(req: PredictRequest):
    model_id = req.model if req.model in MODELS else DEFAULT_MODEL
    cfg = MODELS[model_id]
    m = get_model(model_id)
    labels = [l.strip() for l in req.labels if l.strip()]
    if not labels or not req.text.strip():
        return {"entities": [], "inference_ms": 0, "model": model_id}

    start = time.perf_counter()

    if cfg["backend"] == "gliner2":
        # Build label input — use described labels if provided
        has_descriptions = (
            req.descriptions
            and any(req.descriptions.get(l, "").strip() for l in labels)
        )
        if has_descriptions:
            label_input = {l: req.descriptions.get(l, "").strip() or l for l in labels}
        else:
            label_input = labels

        result = m.extract_entities(
            req.text, label_input, threshold=req.threshold,
            include_confidence=True, include_spans=True,
        )
        # Flatten GLiNER2's nested format to a flat list
        entities = []
        for label_name, ents in result.get("entities", {}).items():
            for e in ents:
                entities.append({
                    "text": e["text"],
                    "label": label_name,
                    "start": e["start"],
                    "end": e["end"],
                    "score": round(e["confidence"], 4),
                })
        entities.sort(key=lambda e: e["start"])
    else:
        raw = m.predict_entities(req.text, labels, threshold=req.threshold)
        entities = [
            {
                "text": e["text"],
                "label": e["label"],
                "start": e["start"],
                "end": e["end"],
                "score": round(e["score"], 4),
            }
            for e in raw
        ]

    elapsed_ms = (time.perf_counter() - start) * 1000

    return {
        "entities": entities,
        "inference_ms": round(elapsed_ms, 1),
        "model": model_id,
        "backend": cfg["backend"],
        "used_descriptions": cfg["backend"] == "gliner2" and bool(
            req.descriptions and any(req.descriptions.get(l, "").strip() for l in labels)
        ),
    }
