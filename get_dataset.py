from roboflow import Roboflow
from ultralytics import YOLO
from dotenv import load_dotenv
import os

load_dotenv()

rf = Roboflow(api_key=os.getenv("ROBOFLOW_API_KEY"))
project = rf.workspace("paint-rtyui").project("facade-defects-detection-8cawg")

dataset = project.version(3).download("yolov8")
