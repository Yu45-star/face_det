from ultralytics import YOLO
import cv2
import numpy as np
import os

class FaceDetector:
    def __init__(self, weights_path: str = "yolov8x-face-lindevs.pt", device: str = "cuda"):
        self.model = YOLO(weights_path)
        self.device = device

    def __call__(self, img):
        """
        Args:
            img: path (str) or BGR (np.ndarray, H*W*3)
        output:
            boxes: [N, 4] (x1, y1, x2, y2)
            scores: [N]
        """

        if isinstance(img, str):
            img_bgr = cv2.imread(img)
            if img_bgr is None:
                raise ValueError(f"Cannot read image from path: {img}")

        else:
            img_bgr = img

        # inference
        results = self.model(img_bgr, device=self.device, verbose=False)
        result = results[0] # simple image

        if result.boxes is None or len(result.boxes) == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                )
        
        boxes_xyxy = result.boxes.xyxy.cpu().numpy().astype(np.float32) # [N, 4]
        scores = result.boxes.conf.cpu().numpy().astype(np.float32)      # [N]

        return boxes_xyxy, scores
    