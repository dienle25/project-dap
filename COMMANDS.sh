#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# COMMANDS.sh — All shell commands to run the pipeline and push to GitHub
# Run from the project root: fetal-ultrasound-ldm-controlnet/
# ─────────────────────────────────────────────────────────────────────────────
set -e

# ── 0. Environment setup ────────────────────────────────────────────────────
python -m venv .venv
source .venv/bin/activate                          # Linux/macOS
# .\.venv\Scripts\activate                         # Windows

pip install --upgrade pip
pip install -r requirements.txt

# ── 0b. Hugging Face login (needed for SD v1.5 download) ───────────────────
cp .env.example .env                               # fill HUGGINGFACE_TOKEN
export HUGGINGFACE_TOKEN=$(grep HUGGINGFACE_TOKEN .env | cut -d= -f2)
huggingface-cli login --token "$HUGGINGFACE_TOKEN"

# ── 0c. Verify dataset ──────────────────────────────────────────────────────
python -c "
import pandas as pd
df = pd.read_csv('data/FETAL_PLANES_DB_data.csv')
print('Columns:', df.columns.tolist())
print('Shape:',   df.shape)
print(df['Plane'].value_counts())
"

# ── 1. HED Edge Extraction (~5 min) ─────────────────────────────────────────
python -c "
from src.config import load_config
from src.hed_extraction import extract_all_hed_edges
config = load_config('configs/config.yaml')
extract_all_hed_edges(config)
"
# OR via main.py:
# python main.py --skip-controlnet --skip-generate --skip-train

# ── 2. ControlNet Fine-tuning (~2–4 h on A100) ──────────────────────────────
python -c "
from src.config import load_config
from src.train_controlnet import train_controlnet
config = load_config('configs/config.yaml')
train_controlnet(config)
"

# ── 3. Synthetic Image Generation (~1 h on A100) ────────────────────────────
python -c "
from src.config import load_config
from src.generate_synthetic import generate_synthetic_images
config = load_config('configs/config.yaml')
generate_synthetic_images(config, config.paths.images_dir)
"
# Verify count:
ls synthetic/fetal_abdomen/*.png | wc -l   # should print 500

# ── 4. Image Quality Metrics ─────────────────────────────────────────────────
python -c "
from src.config import load_config
from src.evaluate import compute_fid, compute_mean_ssim
config = load_config('configs/config.yaml')
ssim = compute_mean_ssim(config.paths.synthetic_dir, config.paths.images_dir, config)
fid  = compute_fid(config.paths.images_dir, config.paths.synthetic_dir, config)
print(f'SSIM: {ssim:.4f}  (paper: 0.821)')
print(f'FID:  {fid:.2f}   (paper: 28.4)')
"

# ── 5. Classifier Training — all 3 conditions (~30 min each × 3) ─────────────
python -c "
from src.config import load_config
from src.train_classifier import run_all_conditions
config = load_config('configs/config.yaml')
results = run_all_conditions(config)
"

# ── 5b. OR run complete pipeline at once ─────────────────────────────────────
# python main.py                         # full pipeline, first run
# python main.py --skip-hed              # edge maps already done
# python main.py --skip-hed --skip-controlnet --skip-generate   # classifier only

# ── 6. Print final results tables ───────────────────────────────────────────
python -c "
import json
from src.evaluate import print_results_tables
with open('results/tables/results.json') as f:
    results = json.load(f)
print_results_tables(results)
"

# ── 7. Git — initialise repo and push to GitHub ──────────────────────────────
git init
git branch -M main

# Add .gitignore first so large files are excluded
git add .gitignore
git commit -m "chore: Add .gitignore"

# Stage all source code
git add requirements.txt
git add configs/config.yaml
git add src/__init__.py src/config.py src/utils.py src/data_loader.py
git add src/hed_extraction.py src/train_controlnet.py
git add src/generate_synthetic.py src/train_classifier.py src/evaluate.py
git add main.py README.md .env.example

git commit -m "chore: Add requirements.txt and project configs"

git add src/config.py src/utils.py
git commit -m "feat: Add config loader with device detection and seed utilities"

git add src/data_loader.py
git commit -m "feat: Add FetalPlanesDataset, SyntheticDataset and DataLoader factory"

git add src/hed_extraction.py
git commit -m "feat: Add HED edge extraction pipeline for Fetal Abdomen images"

git add src/train_controlnet.py
git commit -m "feat: Implement ControlNet fine-tuning training loop"

git add src/generate_synthetic.py
git commit -m "feat: Add synthetic image generation with SSIM quality gate"

git add src/train_classifier.py
git commit -m "feat: Implement ResNet-50 classifier with 3 experimental conditions"

git add src/evaluate.py
git commit -m "feat: Add evaluation metrics (Macro-F1, SSIM, FID) and result tables"

git add main.py
git commit -m "feat: Add main.py sequential pipeline with skip flags"

git add README.md .env.example
git commit -m "docs: Add complete README with architecture diagram and results tables"

# Stage results (if training is complete)
# git add results/tables/results.json results/tables/results.csv
# git commit -m "docs: Add quantitative results (Table II and Table III)"
# git add results/figures/training_curves.png results/figures/qualitative_examples.png
# git commit -m "docs: Add training curves and qualitative synthesis examples"

# Create GitHub remote and push
# Option A: GitHub CLI (recommended)
# gh repo create fetal-ultrasound-ldm-controlnet \
#   --public \
#   --description "Conditional Generative Data Augmentation for Fetal Ultrasound with LDM+ControlNet"
# git push -u origin main

# Option B: Manual — create repo on github.com first, then:
# git remote add origin https://github.com/YOUR_USERNAME/fetal-ultrasound-ldm-controlnet.git
# git push -u origin main

echo ""
echo "✅ All commands complete!"
echo "   Results: results/tables/results.json"
echo "   Figures: results/figures/"
echo "   Logs:    results/logs/pipeline.log"
