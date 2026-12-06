"""
Task 4: Computer Vision Object Detector and Frame-By-Frame Segmenter Pipeline

Per frame:
  1. Gaussian blur            -> remove noise
  2. Adaptive threshold       -> separate objects from background
  3. Contours + pixel bounds  -> keep shapes whose area is between MIN_AREA and MAX_AREA
  4. YOLO (optional)          -> detect object classes, count per class
  5. Overlay                  -> shape count + class counts + FPS on the video
  6. Metrics                  -> saved to metrics.csv, graph saved to metrics.png

Install : pip install opencv-python ultralytics matplotlib numpy
Run     : python cv_pipeline.py --source video.mp4          (video file)
          python cv_pipeline.py --source 0                  (webcam)
          python cv_pipeline.py --source video.mp4 --no-yolo (without YOLO)
Press q to quit when the window is open.
"""
import argparse
import csv
import time
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MIN_AREA = 500        # smallest shape (pixels) to keep
MAX_AREA = 50000      # largest shape (pixels) to keep


def segment(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 7)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = [c for c in contours if MIN_AREA <= cv2.contourArea(c) <= MAX_AREA]
    return kept, thresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--show", action="store_true", help="show live window")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Could not open video source: " + str(args.source))

    model = None
    if not args.no_yolo:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")      # small pretrained model, downloads on first run

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    out = cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"MJPG"), fps_in, (w, h))

    rows, frame_no = [], 0
    class_totals = Counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        t0 = time.perf_counter()

        # --- classical segmentation ---
        t1 = time.perf_counter()
        contours, _ = segment(frame)
        seg_ms = (time.perf_counter() - t1) * 1000
        cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)

        # --- YOLO detection ---
        counts, yolo_ms = Counter(), 0.0
        if model is not None:
            t2 = time.perf_counter()
            res = model(frame, verbose=False)[0]
            yolo_ms = (time.perf_counter() - t2) * 1000
            for box in res.boxes:
                name = model.names[int(box.cls[0])]
                counts[name] += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"{name} {float(box.conf[0]):.2f}", (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        class_totals.update(counts)
        total_ms = (time.perf_counter() - t0) * 1000
        fps = 1000 / total_ms if total_ms > 0 else 0

        # --- overlay text (counts) ---
        lines = [f"Shapes: {len(contours)}", f"FPS: {fps:.1f}"]
        lines += [f"{k}: {v}" for k, v in counts.items()]
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

        out.write(frame)
        rows.append([frame_no, len(contours), sum(counts.values()),
                     round(seg_ms, 2), round(yolo_ms, 2), round(total_ms, 2), round(fps, 2)])
        if args.show:
            cv2.imshow("Pipeline", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release(); out.release(); cv2.destroyAllWindows()
    if not rows:
        raise SystemExit("No frames were processed.")

    with open("metrics.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "shapes", "yolo_detections", "segmentation_ms",
                     "yolo_ms", "total_ms", "fps"])
        wr.writerows(rows)

    n = len(rows)
    print(f"\nFrames processed      : {n}")
    print(f"Average FPS           : {sum(r[6] for r in rows) / n:.2f}")
    print(f"Avg segmentation (ms) : {sum(r[3] for r in rows) / n:.2f}")
    print(f"Avg YOLO (ms)         : {sum(r[4] for r in rows) / n:.2f}")
    print(f"Avg shapes per frame  : {sum(r[1] for r in rows) / n:.2f}")
    print(f"Avg detections / frame: {sum(r[2] for r in rows) / n:.2f}")
    if class_totals:
        print("\nDetections by class (total over all frames | average per frame):")
        for name, c in class_totals.most_common():
            print(f"  {name:15s} {c:6d} | {c / n:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot([r[0] for r in rows], [r[6] for r in rows], color="black")
    ax[0].set_title("FPS per frame"); ax[0].set_xlabel("Frame"); ax[0].set_ylabel("FPS")
    ax[1].plot([r[0] for r in rows], [r[3] for r in rows], color="black", label="Segmentation")
    ax[1].plot([r[0] for r in rows], [r[4] for r in rows], color="black", linestyle="--", label="YOLO")
    ax[1].set_title("Time per frame (ms)"); ax[1].set_xlabel("Frame"); ax[1].legend()
    plt.tight_layout(); plt.savefig("metrics.png", dpi=150)
    print("Saved output.avi, metrics.csv, metrics.png")


if __name__ == "__main__":
    main()
