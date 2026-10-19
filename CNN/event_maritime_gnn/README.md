# Event-Based Maritime Ship Detector -- GNN variant

This is the **graph neural network** counterpart to
[`../event_maritime`](../event_maritime/README.md)'s CNN detector, and the
GNN component of the larger SNN / CNN / GNN / Transformer comparative study
on the same task (see the top-level `README.md`). It reuses that pipeline's
already-built dataset, target encoding, losses, and evaluation protocol
unchanged -- only the model backbone (`model.py`) differs -- so the two are
directly comparable.

## Why a GNN needs a different backbone, not a different pipeline

The rest of the CNN pipeline (event simulation, dataset manifest, CenterNet-
style heatmap/wh/offset target encoding, greedy-IoU evaluation) is
architecture-agnostic: it just needs a model that maps a `(2, H, W)` event
frame to a `(1, H/4, W/4)` heatmap plus two `(2, H/4, W/4)` box-regression
maps. Swapping in a GNN backbone that satisfies the same input/output
contract lets every other stage -- dataset loading, augmentation, loss,
metrics, tracking, visualization -- be reused verbatim, so a fair
architecture comparison only has to vary the one thing this study is about.

## Architecture (`model.py`: `EventGNN`)

Follows the **Vision GNN** idea (Han et al., "Vision GNN: An Image is Worth
Graph of Nodes", NeurIPS 2022): treat each spatial location of a feature map
as a graph node and replace convolution's *fixed* kernel with message
passing over a *dynamic* graph, where a node's edges go to whichever other
nodes are most similar in feature space, not to a fixed spatial pattern.

1. **Stem** (stride 4): identical two stride-2 conv blocks to
   `CenterNetLite`, so both models start from the same output stride.
2. **Downsample to stride 4*2^`--extra-down`** (default: stride 16): running
   graph message passing at full stride-4 resolution isn't memory-tractable
   -- a single VISO frame has 10k-40k+ stride-4 nodes, and every graph layer
   materializes a per-node candidate-neighbor tensor. Vision GNN itself
   avoids this the same way (14x14 ImageNet patches, not raw pixels), so the
   graph-reasoning stage here works on a coarser grid.
3. **Graph body** (`--depth` `GNNBlock`s, each a `Grapher` + `FFN`):
   - `Grapher`: for every node, candidate neighbors are the `--window` x
     `--window` pixels around it (gathered with `F.unfold`); the actual
     edges are the `--k` candidates *closest in feature space* among those
     (a top-k on squared feature distance). The message passed along each
     edge is `MLP([x_i, x_j - x_i])` (EdgeConv-style), max-aggregated over
     the k neighbors -- this is what makes it graph message passing rather
     than an ordinary local convolution: the same node can pull information
     from a different set of neighbors at every forward pass, depending on
     what its features currently look like.
   - `FFN`: a per-node 1x1-conv feed-forward, letting each node mix its own
     channels between rounds of message passing (mirrors a Transformer
     block's attention + MLP split).
4. **Upsample back to stride 4** and fuse (concat + conv) with the stride-4
   stem features as a skip connection, so the small-ship spatial precision
   the graph-reasoning downsampling gave up is restored before the heads.
5. **Heads**: identical heatmap / width-height / offset heads to
   `CenterNetLite`, including the same background-biased heatmap init.

`--width`/`--depth`/`--k`/`--window`/`--extra-down` scale the model up for
GPU training; defaults are sized for a quick CPU smoke test.

## Files

- `model.py` -- `EventGNN` (the model described above).
- `dataset.py`, `centernet_utils.py`, `losses.py`, `eval_utils.py` -- copied
  unchanged from `../event_maritime` (architecture-agnostic: data loading,
  gaussian heatmap target encoding/decoding, focal+L1 loss, greedy-IoU
  metrics). If you change these in one pipeline for a bugfix, mirror the fix
  in the other.
- `train.py` -- the GPU training script (same CLI shape as the CNN's).
- `infer_visualize.py` -- draws predicted vs. ground-truth boxes on a few
  validation event-frames for a quick visual check.
- `track_sequence.py` -- runs the detector across a whole sequence and links
  detections into trails, rendered as an `.mp4`.
- `checkpoints/`, `preview/` -- trained models and rendered output land here.

## Run order

```bash
# Reuses the CNN pipeline's already-built dataset -- no need to re-run
# build_dataset.py or re-simulate events; see ../event_maritime/README.md if
# built_dvs/ doesn't exist yet.

# 1. Train on your GPU machine. Same augmentation config the CNN sweep found
#    best (see ../event_maritime/RESULTS.md) is used here as the starting
#    point for a fair comparison.
python train.py --data-dir ../event_maritime/built_dvs --out-dir checkpoints \
    --epochs 150 --batch-size 16 --device cuda --amp --workers 4 \
    --width 96 --depth 8 --k 9 --window 7 --extra-down 2 \
    --vflip --rotate-deg 10 --gain-jitter 0.15 --gamma-jitter 0.15

# 2. Visualize predictions on a handful of frames
python infer_visualize.py --data-dir ../event_maritime/built_dvs \
    --checkpoint checkpoints/best.pt --n 12 --out-dir preview --device cuda

# 3. Track a full sequence and render a trail video
python track_sequence.py --data-dir ../event_maritime/built_dvs \
    --checkpoint checkpoints/best.pt --sequence ship_045 \
    --out preview/ship_045_tracked.mp4 --device cuda
```

The generated `ship_045` GNN result video is included at
[`preview/ship_045_tracked_gnn.mp4`](preview/ship_045_tracked_gnn.mp4).

On this dev machine (CPU only, no CUDA) a correctness smoke test was run
(`train.py --device cpu --max-train-batches N --epochs M`, small
width/depth) to confirm the full forward/backward/decode/checkpoint loop
works end to end, plus `infer_visualize.py` and `track_sequence.py` against
the resulting checkpoint. **Full training was not run here**; this machine
has no GPU. `--device auto` (default) picks CUDA automatically when you run
it on a GPU machine.

## GPU memory note

The graph body's memory cost scales with `nodes_at_graph_stride x window^2 x
width` (every node materializes a `window x window` candidate-neighbor
tensor before top-k selection). At the default `--extra-down 2` (stride 16)
this is small (a few hundred MB even at `--width 96 --batch-size 16`), but
if you lower `--extra-down` to reason over a finer graph, memory grows
roughly 4x per step reduction -- if you hit an out-of-memory error, raise
`--extra-down` or lower `--window`/`--batch-size` before reaching for
gradient checkpointing.

## Known limitations (carried over from the CNN pipeline, still apply)

- Same small dataset (618 samples, 2 VISO ship sequences) and the same
  fixed 85/15 chronological per-sequence split, so results are comparable to
  `../event_maritime/RESULTS.md` but the underlying data limitations
  (dataset size, DVS-Voltmeter's ON-polarity bias, the `--fps` calibration
  guess) are unchanged -- see `../event_maritime/README.md` for the full
  discussion.
- The `--window`/`--k`/`--extra-down` graph hyperparameters have not been
  swept the way the CNN's augmentation/hyperparameter choices were
  (`../event_maritime/sweep.sh`); the defaults here are reasonable starting
  points, not a tuned result.
- `track_sequence.py`'s tracker is the same minimal greedy IoU/centroid
  matcher as the CNN pipeline's, not a learned or Kalman-filtered tracker.
