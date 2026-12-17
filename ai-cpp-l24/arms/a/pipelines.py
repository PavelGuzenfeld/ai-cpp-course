"""The three stock pipelines of arm A. Heavy imports stay inside the builders so each process loads only its own."""

import os

DEVICE = "cuda"
YOLO_INPUT = 640
RESNET_INPUT = 224
LK_GRID_COLUMNS, LK_GRID_ROWS = 40, 25
LK_WINDOW = (15, 15)
LK_MAX_LEVEL = 3
YOLO_CONFIDENCE, YOLO_IOU = 0.25, 0.7
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Capture:
    def __init__(self, handle):
        self.handle = handle

    def grab(self):
        return self.handle.grab()

    def retrieve(self):
        ok, frame = self.handle.retrieve()
        return frame if ok else None

    def rewind(self):
        import cv2

        self.handle.set(cv2.CAP_PROP_POS_FRAMES, 0)


def open_capture(path):
    import cv2

    handle = cv2.VideoCapture(path)
    if not handle.isOpened():
        raise RuntimeError(f"cannot open {path}")
    return Capture(handle)


def rgb_tensor(frame, size, counter):
    import cv2
    import torch

    rgb = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
    on_device = counter.to_device(torch.from_numpy(rgb), DEVICE)
    return on_device.permute(2, 0, 1).unsqueeze(0).float().div(255)


def build_p1(counter):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.nms import non_max_suppression

    net = YOLO(os.environ["YOLO_WEIGHTS"]).model.to(DEVICE).float().eval()

    def run(frame):
        with torch.inference_mode():
            predictions = net(rgb_tensor(frame, YOLO_INPUT, counter))[0]
            detections = non_max_suppression(predictions, YOLO_CONFIDENCE, YOLO_IOU)[0]
            counter.to_host(detections)

    return run


def build_p2(counter):
    import torch
    import torchvision

    net = torchvision.models.resnet50()
    net.load_state_dict(torch.load(os.environ["RESNET_WEIGHTS"], map_location="cpu"))
    net = net.to(DEVICE).float().eval()
    mean = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)

    def run(frame):
        with torch.inference_mode():
            scores = net((rgb_tensor(frame, RESNET_INPUT, counter) - mean) / std).softmax(1)
            counter.to_host(scores).argmax()

    return run


def build_p3(counter):
    import cv2
    import numpy as np

    columns, rows = np.meshgrid(np.linspace(0, 1919, LK_GRID_COLUMNS), np.linspace(0, 1079, LK_GRID_ROWS))
    points = np.stack([columns.ravel(), rows.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)
    previous = []

    def run(frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if previous:
            cv2.calcOpticalFlowPyrLK(previous[0], grey, points, None, winSize=LK_WINDOW, maxLevel=LK_MAX_LEVEL)
        previous[:] = [grey]

    return run


BUILDERS = {"P1": build_p1, "P2": build_p2, "P3": build_p3}


def build_pipeline(name, counter):
    return BUILDERS[name](counter)
