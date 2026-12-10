# SurfaceGuard AI — Deployment Demo

Streamlit inference app for the SurfaceGuard AI industrial defect segmentation project.

## Included
- `app.py`: upload, preprocessing, SegFormer-B2 inference, four-way flip TTA, masks and overlay
- `best_segformer_b2.pth`: trained checkpoint
- `src/surfaceguard/`: project model implementation and configuration

## Run locally (Ubuntu)

```bash
cd surfaceguard_deployment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload the contents of this folder.
2. Keep `app.py`, `requirements.txt`, `best_segformer_b2.pth`, and `src/` at the repository root.
3. In Streamlit Community Cloud, create an app from that repository.
4. Set the main file path to `app.py`.

The checkpoint is about 110 MB. Confirm the hosting provider's current repository, memory, and runtime limits before publishing. CPU inference may be slower than Kaggle GPU inference.

## Inference notes
- Input is converted to grayscale and resized to 128 × 800.
- The image is expanded to three channels and normalized with the same ImageNet mean/std convention used in the project.
- The saved model scale (1.5x) is part of the `SurfaceNet` architecture.
- Four-way flip TTA is used.
- Per-class threshold, minimum-area, and classification-gate values are read from the checkpoint.
- The validation score shown in the UI is the checkpoint's recorded project validation score, not a leaderboard or production accuracy guarantee.

## Important
This is an academic demonstration, not a certified industrial inspection system. Validate it on representative images before relying on its output.


## Important checkpoint compatibility

This checkpoint uses the Transformers 5.x SegFormer state-dict layout
(`core.model.segformer.stages.*`). Transformers 4.x uses a different
`encoder.*` layout and will fail strict state-dict loading.

Install the included requirements in a fresh virtual environment:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If an older Transformers version is already installed, upgrade it:

```bash
python -m pip install --upgrade "transformers>=5.0,<6"
```

Do not change `strict=True` to `strict=False`; all trained weights must load.
