import os

# The app must never download packages by itself (Ultralytics would, for a picture it cannot read).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
