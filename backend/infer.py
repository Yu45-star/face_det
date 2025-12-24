import cv2
from ultralytics import YOLO
import numpy as np
from backend.llm_parser import parse_instruction_with_gpt4o_mini
from backend.filter import filter_by_rules
from backend.utils import draw_results

# -------- Detect + Glasses classifier --------
class VisionPipeline:
    def __init__(self, face_model, glasses_model, device="cuda"):
        self.detector = YOLO(face_model)
        import torch
        from model import GlassesClassifier
        self.clf = GlassesClassifier(num_classes=2).to(device)
        self.clf.load_state_dict(torch.load(glasses_model))
        self.clf.eval()
        self.device = device

    def __call__(self, img_bgr):
        res = self.detector(img_bgr, device=self.device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()

        results = []
        for box, score in zip(boxes, scores):
            x1,y1,x2,y2 = map(int, box)
            patch = img_bgr[y1:y2, x1:x2]
            if patch.size == 0:
                continue
            patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
            from torchvision import transforms
            import torch
            x = transforms.Compose([
                transforms.ToTensor(),
                transforms.Resize((112,112)),
                transforms.Normalize([0.5]*3,[0.5]*3),
            ])(patch_rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.clf(x)
                prob = torch.softmax(logits, dim=1)[0].cpu().numpy()
            has_gl = bool(prob[1]>0.5)
            results.append({
                "box": [x1,y1,x2,y2],
                "score_face": float(score),
                "score_glasses": float(prob[1]),
                "has_glasses": has_gl
            })
        return results

# Global singleton
_pipeline = VisionPipeline(
    face_model="backend/models/yolov8x-face-lindevs.pt",
    glasses_model="backend/models/glasses_cls.pth"
)

def run_inference(img_bgr, instruction):
    # 1) detection + classification
    results = _pipeline(img_bgr)
    # 2) parse rule
    rules = parse_instruction_with_gpt4o_mini(instruction)
    # 3) filter
    filtered = filter_by_rules(results, rules, img_bgr.shape[1])
    # 4) optionally draw results
    img_out = draw_results(img_bgr, filtered)
    return filtered, img_out
