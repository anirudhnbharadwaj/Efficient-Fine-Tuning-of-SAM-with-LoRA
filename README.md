# Efficient fine-tuning of SAM with LoRA

Adapts the Segment Anything Model (ViT-H, 643.7M parameters) to nuclei instance segmentation by training
**1.04% of its weights**.

[Project page](https://anirudhnbharadwaj.vercel.app/projects/sam-lora) · [Report](report.pdf) · [Dataset: NuInsSeg](https://github.com/masih4/NuInsSeg)

![Prediction on a held-out fold](logs_32/fold_3_final_viz.png)

## Results

Five-fold cross-validation on 665 H&E-stained images.

| Fold | Dice | AJI | PQ |
|---|---:|---:|---:|
| 1 | 0.8109 | 0.5886 | 0.5531 |
| 2 | 0.8162 | 0.5944 | 0.5488 |
| 3 | 0.8529 | 0.6808 | 0.6189 |
| 4 | 0.8198 | 0.6270 | 0.5623 |
| 5 | 0.8169 | 0.6364 | 0.5789 |
| **Average** | **0.8233** | **0.6255** | **0.5724** |

Averages are computed from the per-fold values in [`logs_32/training.log`](logs_32/training.log).

## Method

- **Backbone:** SAM ViT-H, frozen.
- **Adapters:** LoRA on the attention projections of all 32 image encoder blocks and of the mask decoder, with rank 16, alpha 32 and dropout 0.1. This gives 6.69M trainable parameters.
- **Training:** Adam at 1e-4, batch size 4, five epochs per fold, images at 1024 × 1024, two H100 GPUs.
- **Metrics:** Dice, Aggregated Jaccard Index and Panoptic Quality.

## Running it

1. Install the dependencies with `pip install -r requirements.txt`.
2. Download [NuInsSeg](https://github.com/masih4/NuInsSeg) and the `sam_vit_h_4b8939.pth` checkpoint from [Segment Anything](https://github.com/facebookresearch/segment-anything).
3. Set the paths in [`config/params1.json`](config/params1.json).
4. Run `main.py`, or adapt [`run_LoRA_copy.slurm`](run_LoRA_copy.slurm) for a cluster.

| Path | Contents |
|---|---|
| `models/model.py` | SAM with LoRA layers |
| `data/` | Dataset, augmentation and utilities |
| `logs_32/` | Metric curves, fold visualizations and the training log |

Course project for CAP 5516 Medical Image Computing, University of Central Florida, 2025.
