#!/usr/bin/env python3
"""Local web demo for FreqNet.

Run:
    python demo/app.py
    python demo/app.py --rgb demo/checkpoints/resnet56_rgb_60.pt \
        --dct demo/checkpoints/dct_late_concat_shift_60.pt --device cpu

The setup panel in the browser can override the three inputs.
"""

import argparse
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from pipeline import STATE, find_checkpoint, find_jpeg_dir  # noqa: E402

STATIC = HERE / "static"
DEFAULTS = {
    "rgb_path": str(find_checkpoint("rgb")),
    "dct_path": str(find_checkpoint("dct")),
    "data_dir": "",
    "device": "cpu",
}

app = FastAPI(title="FreqNet demo", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class SetupRequest(BaseModel):
    rgb_path: str
    dct_path: str
    data_dir: str | None = None
    device: str = "cpu"


class PredictRequest(BaseModel):
    path: str


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    payload = STATE.status()
    payload["defaults"] = DEFAULTS
    return payload


@app.post("/api/setup")
def setup(request: SetupRequest):
    try:
        return STATE.configure(
            request.rgb_path,
            request.dct_path,
            request.data_dir or None,
            request.device,
        )
    except Exception as error:
        STATE.error = str(error)
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/api/random")
def random_image(class_name: str | None = Query(default=None, alias="class")):
    if not STATE.ready():
        raise HTTPException(status_code=409, detail="models are not loaded")
    try:
        path, _ = STATE.random_item(class_name)
        return STATE.predict_file(path)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/predict")
def predict(request: PredictRequest):
    if not STATE.ready():
        raise HTTPException(status_code=409, detail="models are not loaded")
    try:
        path = STATE.index.resolve(request.path)
        return STATE.predict_file(path)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/api/image")
def image(path: str):
    if STATE.index is None:
        raise HTTPException(status_code=409, detail="dataset is not loaded")
    try:
        resolved = STATE.index.resolve(path)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return FileResponse(resolved, media_type="image/jpeg")


def main():
    parser = argparse.ArgumentParser(description="FreqNet local demo")
    parser.add_argument("--rgb", dest="rgb_path", default=DEFAULTS["rgb_path"])
    parser.add_argument("--dct", dest="dct_path", default=DEFAULTS["dct_path"])
    parser.add_argument("--data", dest="data_dir", default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "auto"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    DEFAULTS.update(
        {
            "rgb_path": str(Path(args.rgb_path).expanduser().resolve()),
            "dct_path": str(Path(args.dct_path).expanduser().resolve()),
            "data_dir": "",
            "device": args.device,
        }
    )
    try:
        resolved_data = find_jpeg_dir(args.data_dir)
        DEFAULTS["data_dir"] = str(resolved_data)
    except FileNotFoundError:
        resolved_data = None

    try:
        STATE.configure(
            args.rgb_path,
            args.dct_path,
            args.data_dir or resolved_data,
            args.device,
        )
        print(f"models loaded on {STATE.device}", flush=True)
        print(f"dataset: {STATE.index.data_dir} ({len(STATE.index.files)} test images)")
    except Exception as error:
        STATE.error = str(error)
        print(f"warning: models not loaded: {error}", flush=True)
        print("open the page and use the setup panel", flush=True)

    print(f"http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
