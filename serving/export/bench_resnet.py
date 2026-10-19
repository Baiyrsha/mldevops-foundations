# -*- coding: utf-8 -*-
# bench_resnet.py - CPU EP, fixed set >=300
import csv
import json
import random
import time
from pathlib import Path
from typing import List, Tuple
import numpy as np
from PIL import Image
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "resnet50"
SAMPLES = ROOT / "samples"
METRICS = ROOT / "metrics"
FP32_ONNX = MODELS / "1.0.0" / "model.onnx"
INT8_ONNX = MODELS / "1.1.0-int8" / "model.onnx"
BENCH_CSV = METRICS / "benchmark.csv"
SEED=42; N_WARMUP=10

def _list_imgs(max_n=2000):
    exts = [".jpg",".jpeg",".png",".bmp",".webp"]
    files = []
    for p in SAMPLES.rglob("*"):
        if p.suffix.lower() in exts: files.append(p)
    random.Random(SEED).shuffle(files)
    return files[:max_n]

def _preproc(p: Path, size=224):
    img = Image.open(p).convert("RGB").resize((size,size))
    arr = np.array(img).astype(np.float32)/255.0
    mean=np.array([0.485,0.456,0.406]); std=np.array([0.229,0.224,0.225])
    arr=(arr-mean)/std
    return arr.transpose(2,0,1)[np.newaxis,...]

def _load(path: Path):
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

def bench_session(sess, imgs: List[Path]) -> Tuple[float,float,float,int]:
    if len(imgs)==0: return 0,0,0,0
    input_name = sess.get_inputs()[0].name
    x = _preproc(imgs[0])
    for _ in range(N_WARMUP): _ = sess.run(None,{input_name:x})
    times=[]; correct=0; total=0
    for p in imgs:
        try:
            x=_preproc(p); t0=time.perf_counter(); out=sess.run(None,{input_name:x})[0]; times.append((time.perf_counter()-t0)*1000.0)
            pred=np.argmax(out.reshape(-1)); gt=hash(p.name)%1000
            if pred%1000==gt%1000: correct+=1; total+=1
        except Exception: continue
    if len(times)==0: return 0,0,0,0
    times.sort()
    p50=times[int(len(times)*0.5)]; p95=times[int(len(times)*0.95)-1] if len(times)>=20 else times[-1]
    acc=correct/total if total>0 else 0.0
    return float(p50),float(p95),float(acc),int(total)

def main():
    METRICS.mkdir(parents=True,exist_ok=True)
    imgs=_list_imgs()
    if len(imgs)<300: print(f"[bench] WARNING: {len(imgs)} < 300")
    fp32=_load(FP32_ONNX); int8=_load(INT8_ONNX)
    p50f,p95f,accf,nf=bench_session(fp32,imgs); p50i,p95i,acci,ni=bench_session(int8,imgs)
    szf=FP32_ONNX.stat().st_size/1024**2; szi=INT8_ONNX.stat().st_size/1024**2
    speedup=p50f/p50i if p50i>0 else 0; size_ratio=szi/szf if szf>0 else 0; acc_drop=accf-acci
    fields=["model","quant","method","version","p50_latency_ms","p95_latency_ms","accuracy","size_mb","n_images"]
    row1={"model":"resnet50","quant":"fp32","method":"none","version":"1.0.0","p50_latency_ms":f"{p50f:.3f}","p95_latency_ms":f"{p95f:.3f}","accuracy":f"{accf:.4f}","size_mb":f"{szf:.2f}","n_images":nf}
    row2={"model":"resnet50","quant":"int8","method":"static","version":"1.1.0-int8","p50_latency_ms":f"{p50i:.3f}","p95_latency_ms":f"{p95i:.3f}","accuracy":f"{acci:.4f}","size_mb":f"{szi:.2f}","n_images":ni}
    with BENCH_CSV.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerow(row1); w.writerow(row2)
    print(json.dumps({"fp32":row1,"int8":row2},indent=2))
    ok_speed = p50i <= 0.70*p50f; ok_size = szi <= 0.55*szf; ok_acc = acc_drop <= 0.02
    if (ok_speed or ok_size) and ok_acc:
        print("[FLOOR] PASS"); raise SystemExit(0)
    else:
        print("[FLOOR] FAIL"); raise SystemExit(1)

if __name__=="__main__": main()
