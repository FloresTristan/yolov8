from ultralytics import YOLO
import os
import cv2
from datetime import datetime
from preprocess_streetview import preprocess_streetview

# ========= CONFIG =========
MODEL_PATH = "paint_defect_yolo/fine_tune_v1/weights/best.onnx"
SOURCE = "streetview_samples/"
OUTPUT_ROOT = "outputs/inference_results"
CONF_THRESHOLD = 0.25
DEVICE = "cuda" if os.system("nvidia-smi >nul 2>&1") == 0 else "cpu"
# DEVICE = "cpu"

USE_PREPROCESSOR = False

# ========= MAIN =========
def main():
    print("🔍 Loading fine-tuned model...")
    model = YOLO(MODEL_PATH)

    run_name = datetime.now().strftime(
        f"run_%Y-%m-%d_%H-%M-%S_{'preprocessed' if USE_PREPROCESSOR else 'raw'}"
    )
    run_dir = os.path.join(OUTPUT_ROOT, run_name)
    detections_dir = os.path.join(run_dir, "detections")
    os.makedirs(detections_dir, exist_ok=True)

    print(f"🗂️  This run will be saved under: {detections_dir}")
    print("🧠 Preprocessor:", "ENABLED" if USE_PREPROCESSOR else "DISABLED")

    images_to_predict = []

    if os.path.isfile(SOURCE):
        print(f"🖼️ Single image mode: {SOURCE}")
        img_paths = [SOURCE]
    elif os.path.isdir(SOURCE):
        print(f"📂 Folder mode: {SOURCE}")
        img_paths = [
            os.path.join(SOURCE, f)
            for f in os.listdir(SOURCE)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ]
    else:
        raise FileNotFoundError(f"❌ Source path not found: {SOURCE}")

    # Preprocess if enabled
    for img_path in img_paths:
        filename = os.path.basename(img_path)
        if USE_PREPROCESSOR:
            print(f"🧠 Preprocessing: {filename}")
            img = preprocess_streetview(img_path)
            temp_path = os.path.join(run_dir, f"pre_{filename}")
            cv2.imwrite(temp_path, img)
            images_to_predict.append(temp_path)
        else:
            images_to_predict.append(img_path)

    # Run YOLO inference once
    if images_to_predict:
        print(f"🔎 Running detection on {len(images_to_predict)} image(s)...")
        results = model.predict(
            source=images_to_predict,
            conf=CONF_THRESHOLD,
            imgsz=640,
            save=True,
            project=run_dir,
            name="detections",
            device=DEVICE,
            exist_ok=True,
            # stream=True if os.path.isdir(SOURCE) else False
        )

    print("\n✅ Inference complete!")
    print(f"📂 All detection results saved to: {detections_dir}")

if __name__ == "__main__":
    main()
