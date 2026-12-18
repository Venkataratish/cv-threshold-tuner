# CV Threshold Tuner

Every object detection model gives a confidence score. Someone still has
to pick the cut-off. Set it too high and real objects disappear. Set it
too low and junk boxes show up everywhere.

I built this small tool to see that trade-off clearly. Move the threshold
and watch which boxes stay, which real objects get missed, and how
precision, recall and F1 change.

> **Current status:** Version 1 is plain Python with no third-party
> dependencies. There is no real model and no real image yet. The sample
> scene in `data/` is fictional boxes I made up by hand to test the maths.
> The numbers here are not a benchmark for any real model.

## Live demo

Try it in the browser:
https://venkataratish.github.io/projects/cv-threshold-tuner/

Drag the slider. At 0.90 only two boxes survive and three real objects
are missed. At 0.20 everything stays, including five wrong boxes. On
this sample, 0.55 keeps all five real objects and drops the junk.

## How it works

```text
detections (label, confidence, box) + ground truth (label, box)
  -> keep detections at or above the threshold
  -> match kept boxes to truth, highest confidence first
  -> a match needs the same label and IoU of 0.5 or more
  -> each true object matches once, duplicates count as wrong
  -> precision, recall and F1 for that threshold
  -> sweep 0.00 to 1.00 and report the best F1
```

The duplicate rule is the part that surprised me. Two boxes on the same
person look fine on screen, but only one can be right.

## Run it

Python 3.11 or newer. No third-party dependencies.

```bash
PYTHONPATH=src python -m threshold_tuner
```

This prints the full sweep table for the fictional sample scene.

## Run tests

```bash
python -m unittest discover -s tests -v
```

12 tests cover IoU, filtering, missed objects, junk boxes, duplicates,
wrong labels, and the best threshold on the sample. CI runs the same
suite on every push.

## What does not work yet

- No real detection model, no real images.
- One tiny hand-made sample scene, so the best threshold here means
  nothing for real data.
- No per-class thresholds yet. A dog and a car may need different cuts.
- No mAP. F1 at one threshold is simpler to explain, so I started there.

Next step for me: run a small pretrained detector on my own photos, save
its boxes, and feed them into this same sweep. I will only share numbers
after I measure them on real images.

## Project structure

```text
data/sample_detections.json   Fictional sample scene (labelled)
demo/index.html               Browser demo, same rules in JavaScript
src/threshold_tuner/          IoU, matching, sweep, and the CLI
tests/test_tuner.py           12 unit tests
```
