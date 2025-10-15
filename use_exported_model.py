from ultralytics import YOLO
import os
print("Current working directory:", os.getcwd())


EXPORTED_MODEL = "paint_defect_yolo/fine_tune_v1/weights/paint_detect.onnx"

onnx = YOLO(EXPORTED_MODEL)

def main():
    results = onnx("streetview_samples/bricksshowing.png")

    return results

if __name__ == "__main__":
    results = main()

    print(results)