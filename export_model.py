from ultralytics import YOLO
import os

# ========= CONFIG =========
MODEL_PATH = "paint_defect_yolo/fine_tune_v1/weights/best.pt"
EXPORT_DIR = "exports"
FORMATS = ["torchscript", "onnx", "openvino"]
DEVICE = "cpu"

def main():
    print(f"📦 Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    # os.makedirs(EXPORT_DIR, exist_ok=True)

    for fmt in FORMATS:
        print(f"\n🚀 Exporting model to format: {fmt}")
        model.export(
            format=fmt,
            device=DEVICE,
            dynamic=True,
            imgsz=640,
            half=False,
            simplify=True,
            opset=12,
            project=EXPORT_DIR,
            batch=50,
        )
        print(f"✅ Export complete: {fmt}")

    print(f"\n🎯 All exported models are in: {os.path.abspath(MODEL_PATH)}")

if __name__ == "__main__":
    main()