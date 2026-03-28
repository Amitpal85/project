import argparse
from ultralytics import YOLO
import cv2
import torch
import os

def main(model_path, image_path, bead_thr=10, spatter_thr=10, porosity_thr=5):
    # GPU check
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Model load
    model = YOLO(model_path)
    model.to(device)

    # Image load
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Error: Image not found!")
        return

    # Prediction
    results = model.predict(image_path, conf=0.25)
    boxes = results[0].boxes
    names = model.names

    print("\n📊 Weld Defect Detection Results:")
    defect_counts = {"Bead Shape": 0, "Spatter": 0, "Porosity": 0}

    for box in boxes:
        cls_id = int(box.cls)
        label = names[cls_id]
        conf = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if "bead" in label.lower():
            defect_counts["Bead Shape"] += 1
        elif "spatter" in label.lower():
            defect_counts["Spatter"] += 1
        elif "porosity" in label.lower():
            defect_counts["Porosity"] += 1

        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    total_defects = sum(defect_counts.values())
    print(f"\nTotal detected defects: {total_defects}")
    print(defect_counts)

    # Threshold checking
    print("\n🔎 Threshold Analysis:")
    if defect_counts["Bead Shape"] > bead_thr:
        print(f"⚠️ Bead Shape defect exceeds {bead_thr}% threshold")
    else:
        print("✅ Bead Shape within limit")

    if defect_counts["Spatter"] > spatter_thr:
        print(f"⚠️ Spatter defect exceeds {spatter_thr}% threshold")
    else:
        print("✅ Spatter within limit")

    if defect_counts["Porosity"] > porosity_thr:
        print(f"⚠️ Porosity defect exceeds {porosity_thr}% threshold")
    else:
        print("✅ Porosity within limit")

    # Save output image
    out_path = os.path.join(os.path.dirname(image_path), "detection_result.jpg")
    cv2.imwrite(out_path, img)
    print(f"\n🖼️ Output saved as: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to YOLO model (.pt)")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--bead_thr", type=float, default=10)
    parser.add_argument("--spatter_thr", type=float, default=10)
    parser.add_argument("--porosity_thr", type=float, default=5)
    args = parser.parse_args()

    main(args.model, args.image, args.bead_thr, args.spatter_thr, args.porosity_thr)
