# Does Explaining an Image Help a Model Recognize Humor?
Karen Song · NEURO 240 / PHYS 240 · Fall 2026

## Quick check (offline, no installation)
Extract the entire ZIP. In a terminal inside Song_Humor_Code, run with Python 3.10 or newer (tested with 3.12).

    python replay.py

This recomputes accuracy, macro F1, answer changes, pair counts, prompt pilots and all 24 probe layers from archived predictions. On Windows, use py instead of python if needed. No GPU, network, accounts or images are needed for this check.

Expected correct counts on the same 682 restricted test images are 495 → 483 for released Qwen3.5-2B and 512 → 469 after LoRA, direct → explanation first. On 710 validation images, the direct-trained layer 24 probe scores 517 directly and 377 after explanations. Refitting on explanation states gives 502. The text classifier gets 513.

## Optional CPU analyses
Use a fresh Python 3.12 environment. Run from this folder.

    python -m pip install numpy scipy scikit-learn
    python intervals.py
    python probes.py text

- replay.py checks IDs, label agreement and group separation and summarizes saved answers.
- intervals.py resamples scene groups for the main paired contrasts and selected validation controls. Estimates are in percentage points.
- probes.py text removes terminal answers, masks explicit uppercase class markers, then refits TF-IDF logistic regression on training prose and evaluates on validation prose. Its other modes extract hidden states and fit probes.
- experiment.py contains data preparation, the fixed prompts, label parser, one-epoch LoRA training, paired inference and two-turn pilots.
- requirements.txt lists the main package versions used for the original GPU work.

## Included results
1 means funny and 0 means not funny. D means direct and E means explanation first. For probes the first letter denotes training context, the second denotes evaluation context.

- results/split.csv contains IDs, labels, file hashes and the fixed scene groups. Training has 2,108 images, validation 710, restricted test 682 and quarantine 42. This is a revised split from the project audit. Grouping used pixels and metadata across partitions and may miss related scenes.
- results/answers.csv contains the four model predictions per validation or test image.
- results/pairs.csv lists 269 geometrically supported opposite-label restricted test pairs, used descriptively.
- results/pilots.csv gives two-turn answers for the same 32 images on both checkpoints and 16 additional LoRA images.
- results/probes.csv contains validation predictions for each layer and context combination.
- results/controls.csv contains layer 24 predictions, intercept-adjusted variants (adj) and text-only predictions.
- results/prose.jsonl contains generated training and validation responses, including the terminal answer removed by probes.py.

## Optional GPU rerun
Use a CUDA machine with a compatible PyTorch build (originally RTX 4090, 24 GB, CUDA 12.8). Install torch 2.11.0 and torchvision 0.26.0 for your GPU, then run the following. Preparation downloads the pinned HumorDB and Qwen releases and checks image hashes. Allow several GB of storage and several hours for the full sequence.

    python -m pip install -r requirements.txt
    python experiment.py prepare
    python experiment.py train
    python experiment.py evaluate --model base
    python experiment.py evaluate --model lora
    python experiment.py pilots --model base
    python experiment.py pilots --model lora
    python probes.py extract
    python probes.py fit

Evaluation defaults to validation. To replicate the frozen test comparison, append --split test to each evaluate command only after fixing the analysis. Do not tune on test. Use a fresh extraction for a new run. New outputs go to work/ and never replace the archived results. Probe extraction uses the archived prose for both splits and the newly trained adapter. Fit prints correct counts for all layers and both intercept adjustments. GPU results may vary.

This submission packages the analysis and portable training/inference code. It reuses the audited split, pilot IDs and saved explanations instead of rebuilding the scene graph or regenerating training prose. Raw images, model weights and activation tensors are omitted. ChatGPT and Codex assisted with experiment design, programming, analysis and packaging as discussed in the report.

## Sources
- V. Jain, F. dos Santos Alves Feitosa and G. Kreiman, HumorDB (ICCV 2025). https://github.com/kreimanlab/HumorDB and https://huggingface.co/datasets/kreimanlab/HumorDB . Derived labels and metadata were regrouped and filtered for this analysis. Author repository license https://creativecommons.org/licenses/by/4.0/
- Qwen team, https://huggingface.co/Qwen/Qwen3.5-2B . Exact model and dataset revisions are in experiment.py.
