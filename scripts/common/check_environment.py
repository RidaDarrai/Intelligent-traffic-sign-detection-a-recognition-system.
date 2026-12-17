import torch
import ultralytics
from ultralytics import YOLO

print("PyTorch:", torch.__version__)
print("Ultralytics:", ultralytics.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    props = torch.cuda.get_device_properties(0)
    print("Total VRAM:", round(props.total_memory / 1024**3, 2), "GB")

    print("CUDA version:", torch.version.cuda)

    # Test that PyTorch can execute an operation on the GPU
    x = torch.randn(1000, 1000, device="cuda")
    y = x @ x
    torch.cuda.synchronize()

    print("GPU computation: SUCCESS")
    print("Allocated VRAM:",
          round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")

else:
    print("ERROR: CUDA is unavailable!")

# Verify that Ultralytics can load pretrained YOLO weights
model = YOLO("yolov8n.pt")
print("YOLO pretrained model: SUCCESS")
