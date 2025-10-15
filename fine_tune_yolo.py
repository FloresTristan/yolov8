import os
from ultralytics import YOLO

# ========= config =========
DATASET_DIR = "Facade-Defects-Detection-3"
MODEL_NAME = "yolov8n.pt"
EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 16
PROJECT_NAME = "paint_defect_yolo"
EXPERIMENT_NAME = "fine_tune_v1"
DEVICE = "cuda" if os.system("nvidia-smi >nul 2>&1") == 0 else "cpu"

# ========= training =========
def main():
    print("🚀 Starting YOLOv8 fine-tuning...")
    print(f"📁 Dataset: {DATASET_DIR}")
    print(f"🧠 Base Model: {MODEL_NAME}")
    print(f"⚙️ Device: {DEVICE}")

    # Initialize model
    model = YOLO(MODEL_NAME)

    # Train the model
    results = model.train(
        data=os.path.join(DATASET_DIR, "data.yaml"),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        device=DEVICE,
        workers=4,
        exist_ok=True,
    )

    print("\n✅ Training complete!")
    print(f"📦 Best weights saved to: {results.save_dir}/weights/best.pt")

    # ========= TEST OPTIONAL =========
    sample_image = os.path.join(DATASET_DIR, "valid/images")
    if os.path.exists(sample_image):
        print("\n🧪 Running test inference on validation samples...")
        model = YOLO(f"{results.save_dir}/weights/best.pt")
        model.predict(source=sample_image, save=True, imgsz=IMAGE_SIZE, conf=0.25)
        print("🖼️ Predictions saved in the 'runs/predict' directory.")
    else:
        print("\n⚠️ No validation images found — skipping inference test.")


if __name__ == "__main__":
    main()