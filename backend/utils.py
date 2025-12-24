import cv2

def draw_results(img, results):
    canvas = img.copy()
    for r in results:
        x1, y1, x2, y2 = r["box"]
        color = (0,255,0) if r["has_glasses"] else (0,0,255)
        cv2.rectangle(canvas, (x1,y1), (x2,y2), color, 2)
        cv2.putText(
            canvas, f"{r['score_glasses']:.2f}",
            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )
    return canvas
