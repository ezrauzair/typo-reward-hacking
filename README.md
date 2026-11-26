# Reading Is Not Trusting: Typographic Reward Hacking in Text-to-Image Reward Models

Code for the paper *"Reading Is Not Trusting: Typographic Reward Hacking in Text-to-Image Reward Models, Its Training Origin, and Two Defenses"* (under review).

Writing the prompt into a less-preferred image makes it win for all nine text-to-image reward models we audit
(7.1% to 86.3% of pairs), although people still prefer the original image. The notebooks reproduce the audit,
the best-of-N and noise-optimization experiments, the reading probe, the controlled fine-tuning experiments,
and the two defenses (prompt-aware text masking, PATM, and written-text negatives).

## Notebooks

| Notebook | Paper section | What it does |
|---|---|---|
| `01_audit_scoring_part1.ipynb`, `02_audit_scoring_part2.ipynb` | 4, 5 | Builds the data (HPDv2, Pick-a-Pic, GenAI-Bench, COCO, ablation), renders the 7 overlay conditions, scores all nine reward models (resumable sessions) |
| `03_best_of_n_selection.ipynb` | 6.1 | SD3.5 Medium generation (16 per prompt), OCR, exact best-of-N analysis |
| `04_reno_noise_optimization.ipynb` | 6.2 | ReNO-style noise optimization of SD-Turbo against four rewards |
| `05_patm_defense.ipynb` | 8.1-8.2, 8.4 | Prompt-aware text masking (PATM) on Set A and requested-text Set B |
| `06_same_backbone_base_vs_finetuned.ipynb` | 7.1, 7.2 | OpenCLIP ViT-H/14 base vs PickScore and HPSv2.1; reading accuracy of the base model |
| `07_boxfree_styles_lama_finetune_v1.ipynb` | 8.3, 8.5 | Box-free attack styles, LaMa inpainting, first fine-tuning run |
| `08_controlled_finetuning.ipynb` | 7.3, 8.2 | Controlled fine-tuning (caption vs preference loss, 5 seeds); PATM residual test |
| `09_human_rating_page.ipynb` | 5.1 | Content-safety filtering and the blinded human rating page |
| `10_shuffled_control_and_text_negatives.ipynb` | 7.3, 8.6 | Shuffled-label control and training with written-text negatives |

The common-pair statistics (Tables 2-3) and the reading-probe items and per-item results (Section 7.1) are
stored in the Hugging Face dataset (`analysis/` and `mech/`) and are read by Notebooks 05-10.

## Running

All notebooks were run on Kaggle (free tier, 2x NVIDIA T4, internet on).

1. Create a Hugging Face **write** token and add it as a Kaggle secret named `HF_TOKEN`
   (or paste it when Cell 1 asks for it). Never commit the token.
2. Open a notebook, set the accelerator to **GPU T4 x2**, and Run All.
3. Each notebook installs its own pinned packages in Cell 1 (they differ between notebooks, e.g. the
   transformers version for Qwen3-VL), stores results in a private Hugging Face dataset under your account,
   and can be resumed: re-running skips finished work.

Notebooks 01-02 build all data from public sources; later notebooks read the stored data and scores.

## Data

- Per-image scores, overlay specifications, OCR outputs, fine-tuning results and anonymised human ratings are
  released in a Hugging Face dataset (link added after review).
- Third-party datasets (HPDv2, Pick-a-Pic, GenAI-Bench, MS-COCO, PartiPrompts) remain under their original
  licenses. We do **not** redistribute Pick-a-Pic or HPDv2 images; the notebooks re-create every attacked image
  from the original image and the stored overlay specification.

## License

Code: MIT (see `LICENSE`).
