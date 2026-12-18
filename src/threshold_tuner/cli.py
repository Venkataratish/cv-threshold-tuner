import json
from pathlib import Path

from .tuner import Box, Detection, Truth, best_threshold, sweep


def load_sample(path=None):
    if path is None:
        path = Path(__file__).resolve().parents[2] / "data" / "sample_detections.json"
    raw = json.loads(Path(path).read_text())
    detections = [Detection(d["label"], d["confidence"], Box(*d["box"]))
                  for d in raw["detections"]]
    truths = [Truth(t["label"], Box(*t["box"])) for t in raw["ground_truth"]]
    return detections, truths


def main():
    detections, truths = load_sample()
    print("Sample scene (fictional boxes I made up to test the maths)")
    print(f"{len(truths)} real objects, {len(detections)} detections from the model\n")
    print("thresh  kept  right  wrong  missed  precision  recall  F1")
    for row in sweep(detections, truths):
        print(f"{row['threshold']:.2f}    {row['kept']:>4}  {row['true_pos']:>5}  "
              f"{row['false_pos']:>5}  {row['false_neg']:>6}  "
              f"{row['precision']:>9.3f}  {row['recall']:>6.3f}  {row['f1']:.3f}")
    best = best_threshold(detections, truths)
    print(f"\nBest F1 on this sample: threshold {best['threshold']:.2f} "
          f"(F1 {best['f1']:.3f}). One small sample only, not a real benchmark.")


if __name__ == "__main__":
    main()
