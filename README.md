# H-ATGNN — Hierarchical Audio Tagging Graph Neural Network

Research code for hierarchical music auto-tagging on
[MTG-Jamendo](https://mtg.github.io/mtg-jamendo-dataset/): a graph neural network
that jointly predicts **mood → genre → sub-genre** labels, with the label
hierarchy encoded directly in the message-passing graph.

The model extends **ATGNN** (Singh et al., *Audio Tagging Graph Neural Network*,
IEEE Signal Processing Letters, 2024) along three axes — text-initialised label
embeddings, a DAG-masked label hierarchy, and cross-modal (CLAP / MuQ-MuLan)
fusion — each of which is independently ablatable from the CLI.

> **Status:** active research code. The full training pipeline (data → precompute
> → train → evaluate) runs end-to-end on GPU; final experiment results are not yet
> committed to this repo; the only metrics below are from a one-chunk smoke run. Session-by-session
> engineering notes live in [`reports/`](reports/). "Table 1" / "Table 2" below
> refer to tables in the external manuscript, not to anything in this repo.
> Multi-seed Table 1 runs (3 seeds) have not been run yet: they need a CUDA GPU
> with PyG and the MTG-Jamendo audio (~64 GB), see [Running on a cloud GPU](#running-on-a-cloud-gpu).
> A one-chunk [smoke-scale result](#smoke-scale-result) was run on 29 Dec 2026; it is
> not the paper result.

---

## Research context

| | |
|---|---|
| **Base method** | ATGNN (Singh et al., IEEE SPL 2024) — patch-graph + patch-label-graph audio tagging |
| **This work** | H-ATGNN: adds a label ontology (8 moods → 15 genres → 48 sub-genres) as a DAG mask over the label-label graph, plus text-LM label initialisation and cross-modal fusion |
| **Dataset** | MTG-Jamendo (autotagging genre + mood/theme subsets, official split-0) |
| **Target claim** | Hierarchical message passing propagates signal from well-represented parent genres to rare sub-genres, narrowing the common-vs-rare mAP gap. Measured by `compute_rare_class_metrics` and `compute_consistency` in `utils/metrics.py` |
| **Write-up** | Manuscript prepared for KSMI / OpenReview submission (not in this repo) |

### Architecture

```
Audio ─► CNN | MERT | MuQ backbone ─► PGN blocks (k-NN patch graph) ─┐
Audio ─► CLAP / MuQ-MuLan encoder ──────────────────────────────────┤─► Gated fusion
Labels ─► Sentence-Transformer (frozen) ────────────────────────────┘        │
                                                                             ▼
                                              H-PLG (level-wise patch→label) ─► H-LLG
                                              (DAG-masked label→label)        ─► heads
```

Ablation axes (`train.py` flags):

- `--text_init` — initialise label embeddings from `all-mpnet-base-v2` instead of randomly
- `--hierarchy` — DAG-masked H-LLG + level-wise H-PLG message passing
- `--clap` / `--cross_modal {clap,muqmulan}` — gated fusion of patch features with a
  pretrained audio-text embedding
- `--backbone {cnn,mert,muq}` — CNN (Table 1) vs. self-supervised backbones (Table 2)

Loss: BCE over all labels + `--lam`-weighted hierarchical consistency term
(`HierarchicalLoss`, `models/hatgnn.py`) that penalises child predictions
exceeding their parent's.

---

## Repository structure

```
train.py                        Training loop, ablation runner, CLI
models/
  hatgnn.py                     HATGNN, PGN / H-PLG / H-LLG blocks, backbones,
                                GatedFusion, MuQLanEmbedder, HierarchicalLoss
utils/
  hierarchy.py                  Mood→genre→sub-genre ontology + DAG mask builder
  dataset.py                    MTG-Jamendo loader (cached specs, mixup, SpecAugment)
  text_embeddings.py            Sentence-Transformer label embedding generator
  metrics.py                    mAP, hierarchy consistency, rare-class metrics
configs/default.py              HATGNNConfig dataclass (all hyperparameters)
scripts/
  download_mtg_jamendo.py       Dataset downloader / verifier
  precompute_spectrograms.py    Offline log-mel cache (.spec.pt)
  precompute_clap.py            Offline CLAP audio embeddings
  precompute_muqmulan.py        Offline MuQ-MuLan audio embeddings
  verify_setup.py               Environment checker
cloud/
  setup.sh                      Dependency installer (auto-detects CUDA version)
  download_data.sh              Dataset download to persistent volume + symlinks
  run_experiment.sh             Launcher: data check → embeddings → train
  run_chain.sh                  Smoke test → wait for data → experiments → shutdown
tests/                          CPU unit tests for hierarchy mask and metrics
reports/                        Dated engineering session reports
```

---

## Setup

Python 3.10+, PyTorch 2.x. PyTorch Geometric extensions must match your CUDA build.

```bash
# requirements.txt pins torch/torchaudio 2.4.1 and torch-geometric 2.7.0, the
# versions recorded in reports/2026-04-02.md. Install a CUDA build of torch first
# if you need GPU (see pytorch.org); the default PyPI wheel is what pip picks otherwise.
pip install -r requirements.txt

# PyG extensions — pick the index matching your torch/CUDA build, e.g. torch 2.4 + cu124:
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.4.0+cu124.html
# CPU-only: -f https://data.pyg.org/whl/torch-2.4.0+cpu.html
```

`torch_cluster` is **required** (not optional): `PGNBlock` calls `knn_graph` on
every forward pass.

Verify:

```bash
python scripts/verify_setup.py
```

CPU-only unit tests (ontology, DAG mask, metrics; no audio or PyG needed):

```bash
pip install pytest && python -m pytest -q tests
```

Optional: `pip install laion-clap` for the CLAP backend, `wandb` for logging
(`--wandb_project`).

---

## Reproduction

### 1. Data

```bash
# Metadata + official splits only (~50 MB)
python scripts/download_mtg_jamendo.py --output data/mtg_jamendo --meta_only

# Audio, one chunk (~3.2 GB, enough for a smoke test)
python scripts/download_mtg_jamendo.py --output data/mtg_jamendo --chunks 0

# Verify
python scripts/download_mtg_jamendo.py --output data/mtg_jamendo --verify
```

Expected layout:

```
data/mtg_jamendo/
  autotagging_moodtheme.tsv
  autotagging_genre.tsv
  splits/split-0/autotagging-{train,validation,test}.tsv
  audio/00/track_0000000.mp3 ...
```

### 2. Precompute (strongly recommended)

Decoding mp3 + computing mel spectrograms at training time is the dominant
bottleneck — the GPU sits idle waiting on the dataloader. Cache them once:

```bash
python scripts/precompute_spectrograms.py --data_root data/mtg_jamendo
```

`dataset.py` picks up `<track>.spec.pt` automatically and falls back to on-the-fly
decoding when a cache file is missing.

Cross-modal embeddings (only needed for `--cross_modal`):

```bash
python scripts/precompute_clap.py      --data_root data/mtg_jamendo
python scripts/precompute_muqmulan.py  --data_root data/mtg_jamendo
```

### 3. Label text embeddings (run once)

```bash
python -m utils.text_embeddings \
    --model sentence-transformers/all-mpnet-base-v2 \
    --output embeddings/label_embs.pt \
    --analyse          # nearest-neighbour sanity check
```

### 4. Train

```bash
# Smoke test — a few steps, verifies the whole path
python train.py --epochs 1 --max_steps 20 --batch_size 8

# Full model
python train.py --text_init --hierarchy --clap --epochs 50 --run_name full_hatgnn

# Table 1 — all six CNN ablations, sequentially
python train.py --run_all_ablations --epochs 50

# Table 2 — self-supervised backbones
python train.py --run_ssl_experiments --epochs 50

# Seeded repeats: --seed (default 0, configs/default.py) seeds python/numpy/torch
# and DataLoader shuffling; give each seed its own --output_dir
for s in 0 1 2; do
    python train.py --run_all_ablations --epochs 50 --seed $s --output_dir outputs/seed$s
done

# Consistency-loss weight sweep
for lam in 0.1 0.3 0.5 1.0; do
    python train.py --text_init --hierarchy --clap --lam $lam --run_name "lam_${lam}"
done
```

Individual ablations:

| Run | Command |
|---|---|
| Baseline (ATGNN replication) | `python train.py --run_name baseline` |
| + text init | `python train.py --text_init --run_name text_init_only` |
| + hierarchy | `python train.py --hierarchy --run_name hierarchy_only` |
| + CLAP | `python train.py --clap --run_name clap_only` |
| text + hierarchy | `python train.py --text_init --hierarchy --run_name text_hierarchy` |
| full | `python train.py --text_init --hierarchy --clap --run_name full_hatgnn` |

Training checkpoints every epoch to `outputs/{run_name}/last.pt`; resume with
`--resume outputs/{run_name}/last.pt`.

### 5. Evaluate

Metrics are computed at the end of each run and written to
`outputs/{run_name}/results.json` (overall / genre / mood mAP, hierarchy
consistency, common-vs-rare sub-genre gap). `--run_all_ablations` additionally
prints a summary table and writes `outputs/ablation_summary.json`.

---

## Smoke-scale result

> **Not the paper result.** One seed, one CNN ablation (the ATGNN baseline) and one
> MTG-Jamendo audio chunk. It shows that the pipeline turns audio into a real test
> metric end to end. With about a hundred training tracks and a few dozen test tracks
> the numbers are noisy and say nothing about H-ATGNN versus ATGNN; Table 1 needs the
> 20-chunk, 3-seed runs above.

> **This result predates a fix.** It was recorded before the loader read the official
> all-category split files and every tag per track, before evaluation returned the
> rare/common sub-genre mAPs, and before `cloud/setup.sh` pinned `torch-geometric`.
> The notes below describe the code at `94c8aa8`. Nothing has been re-run since, so
> these numbers are not comparable with output from the current code.

**Labels in the current code.** Genre and mood/theme tags come from
`autotagging-{split}.tsv`. A sub-genre is positive when the track carries a matching
genre tag (for example `genre---techno`). Metrics count explicit labels only; the
0.5 weak labels derived from the ontology are used for training. Rare and common
sub-genres are split at 200 training tracks, and the gap is `nan` when either group
has no class to score. Jamendo has no `joyful`, `tense` or `aggressive` mood tag, and
several ontology sub-genres have no tag either, so those classes are never scored.

**Smallest run.** The `baseline` ablation (no `--text_init`, no `--hierarchy`, no
cross-modal fusion) on audio chunk `00`, seed 0. It needs no label text embeddings,
no CLAP or MuQ-MuLan embeddings and no pretrained SSL weights, only the metadata,
the official split-0 files and one 5.4 GB audio chunk. Chunk `00` holds 586 tracks;
in the earlier CPU smoke test about 112 of them fell in the training split
([`reports/2026-03-25.md`](reports/2026-03-25.md)), and the 15-chunk run in
[`reports/2026-04-02.md`](reports/2026-04-02.md) had a train / validation / test ratio
of roughly 1986 / 746 / 877. The run below found 112 / 41 / 46 tracks.

**Commands** (on a single-GPU Linux box, from the repo root):

```bash
bash cloud/setup.sh                                                  # deps, auto-detects CUDA
pip install torch-geometric==2.7.0                                   # setup.sh is unpinned; see "Deviation"
python scripts/download_mtg_jamendo.py --output data/mtg_jamendo --chunks 0   # metadata + splits + chunk 00
python scripts/download_mtg_jamendo.py --output data/mtg_jamendo --verify
python scripts/precompute_spectrograms.py --data_root data/mtg_jamendo      # cache log-mels once
python train.py --run_name smoke_baseline_chunk00_seed0 --seed 0 \
    --epochs 50 --batch_size 24 --output_dir outputs/smoke
```

The dataset loader keeps only tracks whose audio is present, so no extra flag is
needed to restrict training to chunk `00`. Test metrics land in
`outputs/smoke/smoke_baseline_chunk00_seed0/results.json`; print the table row with:

```bash
python - <<'EOF'
import json
m = json.load(open("outputs/smoke/smoke_baseline_chunk00_seed0/results.json"))["test_metrics"]
gap = m["mAP_subgenre_common"] - m["mAP_subgenre_rare"]
print(" | ".join(f"{v:.4f}" for v in (m["mAP_all"], m["mAP_mood"], m["mAP_genre"],
                                     m["mAP_subgenre"], m["consistency_overall"], gap)))
EOF
```

**Estimated time and cost.** This estimate was made before the run, from the repo's
own notes; the measured figures are under the results table:

| Step | Estimate | Basis |
|---|---|---|
| `cloud/setup.sh` | ~3 min | [`cloud/README.md`](cloud/README.md) |
| Download metadata + chunk `00` (5.4 GB) | ~5–15 min | depends on the pod's link to the MTG CDN |
| Precompute spectrograms | ~5–10 min, CPU | 0.5–2 s per file ([`reports/2026-04-02.md`](reports/2026-04-02.md)) |
| Train 50 epochs + test | ~5–10 min of GPU time | ~5 steps per epoch at batch size 24 on cached spectrograms |
| **Total pod time** | **~20–40 min on one A10 or L4 (24 GB)** | |

The GPU is busy for only a few minutes; most of the pod time is download and
caching. At RunPod's on-demand L4 price of $0.69/hr (pricing page, 17 Dec 2026)
that is about $0.25–0.50, and an A10 at a similar hourly rate costs about the same.
The CNN baseline fits comfortably in 24 GB.

One caveat on the schedule: `lr_warmup` is 1,000 optimizer steps
(`configs/default.py`) and the scheduler steps once per batch, so ~250 steps on one
chunk never leave linear warmup, and the learning rate peaks at about a quarter of
`--lr`. The numbers below are therefore a pipeline check, not a tuned baseline.

| Run | Audio | Seed | Epochs | Test mAP (all) | mood | genre | sub-genre | Consistency | Rare gap |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` (ATGNN) | chunk `00` | 0 | 50 | 0.0800 | 0.0800 | 0.0000 (no labels) | 0.0000 (no labels) | 0.8502 | 0.0000 (not computed) |

Run on 29 Dec 2026 at commit `94c8aa8`. The test metrics use the checkpoint with the
best validation mAP (0.1584, epoch 8 of 50).

**How to read this row:**

- **Genre and sub-genre were not evaluated.** `utils/dataset.py` reads
  `splits/split-0/{train,validation,test}.tsv`, which the downloader fills from the
  mood/theme subset. Those files contain no genre tags, so every genre and sub-genre
  target is zero and `compute_map` returns 0.0 when no class has a positive.
- **The mAP averages two classes.** With the loader's label parsing, the 46 test tracks
  have positives for only two of the eight moods: energetic (3 tracks) and dark (2).
  The loader also keeps only the first tag of tracks that have several.
- **The rare gap is not a measurement.** `evaluate()` does not return the rare and
  common sub-genre mAPs, so the snippet above falls back to 0 for both.

The first two points come from the data loading, not the chunk size, so check them
before the full Table 1 runs.

**Measured time and cost.** One Vast.ai A10 (24 GB, $0.253/hr) instead of RunPod, with
the `pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime` image. The instance was up for
86 min and cost about $0.38.

| Step | Measured |
|---|---|
| `cloud/setup.sh` | under 1 min |
| Download metadata + chunk `00` | 44 min (about 2.1 MB/s from the CDN) |
| Precompute spectrograms | 2 min |
| Train 50 epochs + test | 7 min |
| Idle after the failed first attempt | 30 min |

**Deviation.** The first training attempt crashed in the first forward pass, before
any metric: `cloud/setup.sh` installs `torch-geometric` unpinned and got 2.8.1, whose
`knn_graph` needs `pyg-lib>=0.6.0`. Installing 2.7.0, the version pinned in
`requirements.txt`, fixed it, and the same training command then ran once to
completion. The `pip install` line above was added for this reason.

---

## Running on a cloud GPU

Local CPU training is smoke-test only. The `cloud/` scripts target RunPod (and
work on any box with a persistent volume). Set `STORAGE_ROOT` to the volume mount
path — `/workspace` on RunPod pods, `/runpod-volume` for a Network Volume,
`/home/ubuntu/storage` on Lambda Labs.

```bash
git clone https://github.com/euisuh/atgnn-genre.git && cd atgnn-genre
bash cloud/setup.sh                       # deps, auto-detects CUDA

export STORAGE_ROOT=/workspace
bash cloud/download_data.sh               # 20 stratified chunks (~64 GB), default
# --small (10 chunks) | --full (all 100) | --chunks 0 5 10 | --meta_only

bash cloud/run_experiment.sh --run_all_ablations --epochs 50
```

Chunks are downloaded evenly spaced rather than sequentially: MTG-Jamendo orders
tracks by ID, so consecutive chunks skew toward a narrow slice of the catalogue.

Fully automated pipeline (smoke test → wait for download → experiments → shutdown):

```bash
AUTO_SHUTDOWN=1 bash cloud/run_chain.sh --table 1
```

Data, embeddings and outputs live under `${STORAGE_ROOT}` and are symlinked into
the repo, so they survive pod termination. Pull results back with:

```bash
rsync -avz <user>@<host>:${STORAGE_ROOT}/outputs/ outputs/
```

See [`cloud/README.md`](cloud/README.md) for instance-type recommendations.

---

## Contributions

- **H-LLG** — label-label graph attention masked by a mood→genre→sub-genre DAG, so
  a label only exchanges messages with its ontological neighbours instead of all
  labels (`HierarchicalLLGBlock`, `utils/hierarchy.build_hierarchy`).
- **H-PLG** — level-wise patch→label message passing, with separate k-NN
  neighbourhoods per hierarchy level.
- **Text-initialised label nodes** — label embeddings seeded from a frozen
  sentence-transformer, giving the label graph semantic structure before training.
- **Cross-modal gated fusion** — CLAP or MuQ-MuLan clip embeddings fused into
  patch features through a learned gate, with an offline precompute path so the
  frozen encoder never runs in the training loop.
- **Hierarchical consistency loss** — penalises a child label scoring above its
  parent; reported as an explicit consistency metric alongside mAP.
- **Reproduction harness** — single-flag ablations, one-command cloud runs, offline
  spectrogram/embedding caches, resumable checkpoints.

Engineering decisions and their rationale are logged per session in
[`reports/`](reports/).

---

## License

MIT (see [`LICENSE`](LICENSE)).

---

## Citation

To cite this code, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button reads it). The manuscript is not yet public; cite it instead once it is.

This repository builds on:

- Singh et al., *ATGNN: Audio Tagging Graph Neural Network*, IEEE Signal Processing Letters, 2024
- Bogdanov et al., *The MTG-Jamendo Dataset for Automatic Music Tagging*, ICML ML4MD Workshop, 2019
- Wu et al., *Large-Scale Contrastive Language-Audio Pretraining (CLAP)*, ICASSP 2023
- Zhu et al., *MuQ / MuQ-MuLan: Self-Supervised Music Representation Learning*, 2025
