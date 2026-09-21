# Event-Based Maritime Ship Detection

This project detects and tracks ships in satellite video by simulating what
an **event camera** (a sensor that only reports pixel brightness *changes*,
not full frames) would see, then training an object detector on that
simulated event data. It's the CNN and GNN pieces of a larger comparative
study (SNN vs. CNN vs. GNN vs. Transformer) on the same task: both detectors
share the same event dataset, target encoding, loss, and evaluation
protocol, and differ only in backbone architecture, so their results are
directly comparable.

## Why simulate an event camera at all?

Real event-camera footage of ships doesn't exist in any public dataset, but
regular satellite video does (VISO). So instead of skipping the "event"
part of "event-based," this project runs the source video through
**DVS-Voltmeter** — a published, physics-based simulator that models how a
real event sensor's circuitry actually behaves (including its noise) — to
generate realistic synthetic event data frame-by-frame. Everything
downstream (the detector, the training, the results) then operates on that
simulated event stream, not the original video frames.

## How the pipeline works

1. **Input**: VISO `ship/045` and `ship/047` — two short satellite video
   clips with per-frame ship bounding-box ground truth (3 ships and 1 ship
   respectively).
2. **Event simulation** (`build_dataset.py`): feeds each pair of
   consecutive frames through DVS-Voltmeter, producing a 2-channel
   (brightness increased / brightness decreased) event image per frame
   transition — this is what the detector actually sees, not the original
   photograph.
3. **Detector** (`model.py`, CenterNet-style): a compact CNN that predicts
   a heatmap of "ship center" likelihood plus per-pixel width/height/offset,
   so it naturally handles a frame with 0, 1, 2, or however many ships,
   instead of being hard-coded to a fixed number of boxes. The GNN variant
   (`CNN/event_maritime_gnn/model.py`) predicts the exact same
   heatmap/width-height/offset triplet, but from a graph neural network
   (Vision GNN-style dynamic graph message passing) instead of plain
   convolutions -- see its README for the architecture.
4. **Training** (`train.py`): 150 epochs, AdamW + cosine learning-rate decay
   + mixed precision on GPU. A hyperparameter/augmentation sweep
   (`sweep.sh`) found that rotating and flipping the event frames during
   training matters far more than brightness/contrast jitter for this small
   dataset — the final config combines rotation, vertical flip, and mild
   photometric jitter.
5. **Tracking** (`track_sequence.py`): a lightweight frame-to-frame
   matching algorithm links each frame's independent detections into
   persistent per-ship trails across an entire video, rendered as an
   annotated `.mp4`.
6. **Diagnostics**: `compare_real_events.py` renders the original video
   frame side-by-side with its simulated event frame (both with
   ground-truth and predicted boxes drawn), so simulation quality and
   detector accuracy can be checked visually rather than taken on faith;
   `infer_visualize.py` does the same as static before/after images.

## Results

The final trained model reaches **mean IoU 0.67, precision 0.78, recall
0.95** on held-out validation frames — see
[`CNN/event_maritime/RESULTS.md`](CNN/event_maritime/RESULTS.md) for the
full methodology, the evaluation protocol (fixed train/val split, IoU
matching), and the complete augmentation/hyperparameter ablation table.

Two non-obvious bugs were found and fixed along the way, both documented in
git history: a floating-point precision bug in the loss function that only
showed up under mixed-precision training (it silently produced `NaN`
losses and derailed training partway through a run), and a missing
gradient-clipping safeguard that let a single unstable batch permanently
knock training off course.

## Repository layout

```
CNN/event_maritime/     <- the CNN pipeline (start here)
  build_dataset.py        runs DVS-Voltmeter, builds the training set
  model.py, losses.py,
  centernet_utils.py       the detector itself
  dataset.py, train.py     training data loading, augmentation, the training loop
  track_sequence.py        renders a full tracked video
  infer_visualize.py       GT-vs-predicted box images
  compare_real_events.py   real-video-vs-simulated-events comparison video
  sweep.sh,
  summarize_sweep.py       the augmentation/hyperparameter ablation study
  checkpoints/, preview/,
  sweep/                   trained models, rendered videos, ablation logs
  README.md                full run instructions
  RESULTS.md               methodology + final numbers

CNN/event_maritime_gnn/ <- the GNN pipeline: same dataset/loss/eval as
                            event_maritime above (built once, shared), only
                            model.py's backbone differs (dynamic graph
                            message passing instead of convolutions)
  model.py                 EventGNN detector
  dataset.py, losses.py,
  centernet_utils.py,
  eval_utils.py             copied unchanged from event_maritime (mirror any
                             bugfix into both)
  train.py, infer_visualize.py,
  track_sequence.py         same CLI shape as event_maritime's
  README.md                 architecture + run instructions

CNN/ (top-level files)  <- an earlier, simpler prototype (ship/045 only,
                            fixed-3-box regression on 50 coarse time bins)
                            that the pipeline above replaced; kept for
                            reference, see CNN/README_pipeline.md

DVS-Voltmeter-main/     <- the third-party event-camera simulator this
                            project drives (not written by this project)

Neuromorphic Camera/VISO/  <- the source satellite video and ground-truth
                               ship bounding boxes
```

## Getting started

See [`CNN/event_maritime/README.md`](CNN/event_maritime/README.md) for the
full step-by-step run instructions for the CNN pipeline (build the dataset,
train, visualize, track), and
[`CNN/event_maritime_gnn/README.md`](CNN/event_maritime_gnn/README.md) for
the GNN pipeline, which reuses that same built dataset.
