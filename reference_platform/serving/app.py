# -*- coding: utf-8 -*-
# serving/app.py
# FastAPI + ONNX Runtime + Prometheus метрики

import io
import time
from typing import Optional

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from serving.registry import registry

app = FastAPI(title="mldevops-foundations-serving", version="1.0.0")

REQUESTS = Counter("inference_requests_total", "Total inference requests", ["endpoint", "method", "status", "model", "version"])
LATENCY = Histogram("inference_latency_seconds", "Inference latency in seconds", ["endpoint", "model", "version"], buckets=(0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5,1.0,2.0))

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/models")
def list_models():
    return {"models": registry.list()}

@app.post("/models/activate/{name}/{version}")
def activate_model(name: str, version: str):
    ok = registry.activate(name, version)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Model not found: {name}/{version}")
    return {"status": "activated", "name": name, "version": version, "active": True}

@app.get("/metrics")
def metrics():
    return PlainTextResponse(content=generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)

def _preprocess_cls(img: Image.Image, size: int = 224) -> np.ndarray:
    img = img.convert("RGB").resize((size, size))
    arr = np.array(img).astype(np.float32)/255.0
    mean = np.array([0.485,0.456,0.406], dtype=np.float32); std = np.array([0.229,0.224,0.225], dtype=np.float32)
    arr = (arr-mean)/std
    return arr.transpose(2,0,1)[np.newaxis,...]

def _postprocess_cls(logits: np.ndarray, topk: int = 5):
    logits = logits.reshape(-1)
    exp = np.exp(logits - np.max(logits)); probs = exp/np.sum(exp)
    idx = np.argsort(probs)[::-1][:topk]
    return [{"class_id": int(i), "score": float(probs[i])} for i in idx]

def _preprocess_det(img: Image.Image, size: int = 640) -> np.ndarray:
    img = img.convert("RGB"); w,h = img.size
    scale = size/max(w,h); nw,nh = int(w*scale), int(h*scale)
    res = Image.new("RGB",(size,size),(114,114,114)); res.paste(img.resize((nw,nh)),((size-nw)//2,(size-nh)//2))
    arr = np.array(res).astype(np.float32)/255.0
    return arr.transpose(2,0,1)[np.newaxis,...]

@app.post("/infer/{name}/{version}")
async def infer(name: str, version: str, file: UploadFile = File(...)):
    endpoint = "infer"; t0 = time.perf_counter()
    got = registry.get(name, version)
    if got is None:
        REQUESTS.labels(endpoint=endpoint, method="POST", status="404", model=name, version=version).inc()
        LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
        raise HTTPException(status_code=404, detail=f"Model not found: {name}/{version}")
    entry, sess = got; task = (entry.meta or {}).get("task","unknown")
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        REQUESTS.labels(endpoint=endpoint, method="POST", status="400", model=name, version=version).inc()
        LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
        raise HTTPException(status_code=400, detail="Invalid image")
    try:
        if task == "classification":
            inp = _preprocess_cls(img); iname = sess.get_inputs()[0].name if sess.get_inputs() else "input"
            out = sess.run(None,{iname:inp})[0]; res = {"model":f"{name}/{version}","task":task,"predictions":_postprocess_cls(out)}
            status="200"
        elif task == "detection":
            inp = _preprocess_det(img); iname = sess.get_inputs()[0].name if sess.get_inputs() else "images"
            out = sess.run(None,{iname:inp})[0]
            res = {"model":f"{name}/{version}","task":task,"detections":{"count": int(out.shape[0]) if hasattr(out,'shape') and out.ndim>=2 else 0}}
            status="200"
        else:
            inp = _preprocess_cls(img); iname = sess.get_inputs()[0].name if sess.get_inputs() else "input"
            out = sess.run(None,{iname:inp})[0]; res = {"model":f"{name}/{version}","task":task,"predictions":_postprocess_cls(out)}
            status="200"
    except Exception as e:
        REQUESTS.labels(endpoint=endpoint, method="POST", status="500", model=name, version=version).inc()
        LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")
    REQUESTS.labels(endpoint=endpoint, method="POST", status=status, model=name, version=version).inc()
    LATENCY.labels(endpoint=endpoint, model=name, version=version).observe(time.perf_counter()-t0)
    return JSONResponse(content=res, status_code=int(status))
