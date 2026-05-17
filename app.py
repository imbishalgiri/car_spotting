# Testing the setup of the environment

import torch
from ultralytics import YOLO

# check for availability in my machine
print(f"pytorch version: {torch.__version__}")
print(f"mps available: {torch.backends.mps.is_available()}")
print(f"MPS Built: {torch.backends.mps.is_built()}")


# pick best device automatically
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f" \n Using device: {device}")


# load the model
model = YOLO("yolov8n.pt")

print(f" \n Model loaded successfully")
print(f"Model classes (first 10): {list(model.names.values())[:20]}")