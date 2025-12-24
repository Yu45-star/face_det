# frontend/gradio_app.py
import os
import sys

import cv2
import gradio as gr
import numpy as np

# Make sure project root is importable when running this file directly.
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.infer import run_inference

def infer_fn(image, instruction):
    if image is None:
        raise gr.Error("Please upload image first.")
    
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    filtered, img_out = run_inference(img, instruction)
    img_vis = cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB)
    return img_vis

app = gr.Interface(
    fn=infer_fn,
    inputs=[
        gr.Image(type="pil"),
        gr.Textbox(lines=1, placeholder="Enter natural language commands…")
    ],
    outputs="image",
    examples=[
        ["img/test.jpg", "Find the person on the right wearing glasses."],
        ["img/test.jpg", "Find someone not wearing glasses"]
    ]
)

if __name__ == "__main__":
    app.launch()
