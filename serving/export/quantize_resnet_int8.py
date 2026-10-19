# -*- coding: utf-8 -*-
# quantize_resnet_int8.py - static QDQ
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

ROOT = Path(__file__).resolve().parents[2]
FP32_DIR = ROOT / "models" / "resnet50" / "1.0.0"
INT8_DIR = ROOT / "models" / "resnet50" / "1.1.0-int8"
SAMPLES_DIR = ROOT / "samples"

FP32_ONNX = FP32_DIR / "model.onnx"
INT8_ONNX = INT8_DIR / "model.onnx"
INT8_DIR.mkdir(parents=True, exist_ok=True)

def _list_images(max_n=512):
    exts = [".jpg",".jpeg",".png",".bmp",".webp"]
    files = []
    for p in SAMPLES_DIR.rglob("*"):
        if p.suffix.lower() in exts:
            files.append(p)
            if len(files)>=max_n: break
    return files

class ResNetCalib(CalibrationDataReader):
    def __init__(self, imgs: List[Path], size=224):
        self.imgs = imgs; self.size=size; self.idx=0
    def get_next(self):
        if self.idx>=len(self.imgs): return None
        p = self.imgs[self.idx]; self.idx+=1
        try:
            img = Image.open(p).convert("RGB").resize((self.size,self.size))
            arr = np.array(img).astype(np.float32)/255.0
            mean=np.array([0.485,0.456,0.406]); std=np.array([0.229,0.224,0.225])
            arr=(arr-mean)/std; arr=arr.transpose(2,0,1)[np.newaxis,...]
            return {"input": arr}
        except Exception:
            return self.get_next()

def main():
    if not FP32_ONNX.exists():
        raise FileNotFoundError(f"Missing {FP32_ONNX}. Run export_resnet50.py first.")
    imgs = _list_images()
    if len(imgs)==0:
        print("[quantize] WARNING: no images in samples/. Using random calib (demo).")
        class Dummy(CalibrationDataReader):
            def __init__(self): self.n=0
            def get_next(self):
                if self.n>=32: return None
                self.n+=1
                return {"input": np.random.randn(1,3,224,224).astype(np.float32)}
        dr = Dummy()
    else:
        print(f"[quantize] using {len(imgs)} images")
        dr = ResNetCalib(imgs)
    quantize_static(model_input=str(FP32_ONNX), model_output=str(INT8_ONNX), calibration_data_reader=dr, quant_format=QuantFormat.QDQ, per_channel=False, weight_type=QuantType.QInt8)
    print(f"[quantize] saved -> {INT8_ONNX}")

if __name__ == "__main__":
    main()
