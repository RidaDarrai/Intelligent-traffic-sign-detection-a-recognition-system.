
from ultralytics import YOLO

# Load COCO-pretrained YOLOv8 Nano
model = YOLO("yolov8n.pt")

# Short pilot experiment
results = model.train(
    data="data/yolo/gtsdb/gtsdb.yaml",

    epochs=3,
    imgsz=640,
    batch=2,

    device=0,
    workers=0,

    # omit 'project': a relative project is nested as runs/<task>/<project>,
    # so project="runs/detect" would save to runs/detect/runs/detect/
    name="gtsdb_pilot",

    patience=3,
    plots=True,
    cache=False,
)
