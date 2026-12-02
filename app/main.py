"""
FastAPI Alkalmazás - Kézírott Számjegy- és Képletfelismerő Rendszer.
Egyetlen önálló, lokális Python szerver. NEM használ külső AI felhőszolgáltatást vagy AI agenst.
A saját betanított modelljeinket (PyTorch CNN és Scikit-Learn SGDClassifier) és a SymPy motort futtatja.
"""

import os
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app.models.manager import ModelManager
from app.pipeline.preprocessor import process_canvas_image
from app.pipeline.parser import parse_symbols_to_expression
from app.pipeline.solver import solve_math

app = FastAPI(
    title="Handwritten Math & Digit Recognizer",
    description="Önálló gépi tanulási alapú kézírás- és képletfelismerő webalkalmazás",
    version="1.0.0"
)

# Modellkezelő példányosítása
model_manager = ModelManager()

# Statikus fájlok kiszolgálása (HTML, CSS, JS)
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Assets mappa statikus kiszolgálása a generált diagramokhoz
assets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets"))
os.makedirs(assets_dir, exist_ok=True)
app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


class RecognizeRequest(BaseModel):
    image: str  # Base64 formátumú rajz a HTML5 canvas-ről
    model: Optional[str] = "cnn"  # "cnn" vagy "sgd"
    compare_all: Optional[bool] = False  # Ha igaz, mindkét modellt összehasonlítja


@app.get("/")
async def get_index():
    """Főoldal kiszolgálása."""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "Handwritten Math Recognizer API fut. Az index.html készülőben van."})


@app.post("/api/recognize")
async def recognize(request: RecognizeRequest):
    """
    Kézírás felismerése a rajzvászonról.
    1. Karakterek és szimbólumok szegmentálása (OpenCV).
    2. Osztályozás a kiválasztott modellel (vagy mindhárommal).
    3. Térbeli szintaxis elemzés és képlet rekonstrukció.
    4. PhotoMath kiértékelés (SymPy).
    """
    if not request.image:
        raise HTTPException(status_code=400, detail="Nem érkezett képadat.")

    try:
        # 1. Képfeldolgozás és karakter szegmentálás
        extracted_symbols = process_canvas_image(request.image)

        if not extracted_symbols:
            return {
                "status": "empty",
                "message": "Nem található felismert rajz a vásznon.",
                "symbols": [],
                "expression": "",
                "math_result": None
            }

        # 2. Szimbólumok osztályozása
        processed_symbols = []
        for item in extracted_symbols:
            img_arr = item["image_array"]
            box = item["box"]

            if request.compare_all:
                comparison = model_manager.compare_models(img_arr)
                primary_pred = comparison.get(request.model, comparison["cnn"])
                processed_symbols.append({
                    "box": box,
                    "prediction": primary_pred["prediction"],
                    "confidence": primary_pred["confidence"],
                    "comparison": comparison
                })
            else:
                pred_res = model_manager.predict_single(img_arr, request.model)
                processed_symbols.append({
                    "box": box,
                    "prediction": pred_res["prediction"],
                    "confidence": pred_res["confidence"],
                    "top3": pred_res.get("top3", [])
                })

        # 3. Képlet szintaxis elemzés (Pl. "2*x + 4 = 10" vagy "[[1, 2], [3, 4]]")
        raw_expression = parse_symbols_to_expression(processed_symbols)

        # 4. PhotoMath megoldó motor hívása (SymPy)
        math_result = solve_math(raw_expression)

        return {
            "status": "success",
            "symbols_count": len(processed_symbols),
            "symbols": processed_symbols,
            "raw_expression": raw_expression,
            "math_result": math_result
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.get("/api/metrics")
async def get_metrics():
    """Modellek összehasonlító metrikáinak lekérdezése (pontosság, méret, késleltetés)."""
    return {
        "status": "success",
        "metrics": model_manager.metrics,
        "classes": model_manager.metrics.get("classes", [
            '0','1','2','3','4','5','6','7','8','9','+','-','*','/','=','[',']','x','y'
        ])
    }


@app.post("/api/reload-models")
async def reload_models():
    """Betanítás után a modellek újratöltése a memóriába újraindítás nélkül."""
    model_manager.load_models()
    return {"status": "success", "message": "Modellek sikeresen újratöltve."}
