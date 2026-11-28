#!/bin/bash
# Download the Pixel Art Atlas (CC0, 259 MB) and build both training files from it:
#   $ESP32AI/data/sprites-all   all 1.4M sprites, for the first stage (about 850 MB)
#   $ESP32AI/data/sprites32     the 16 character types only, for fine-tuning (37 MB)
# Uses the 32-colour palette in this folder (palette32.npy), so results match ours;
# palette.py can fit a new one.
set -e
cd "$(dirname "$0")"
ESP32AI=${ESP32AI:-$HOME/esp32-ai}
PY=$ESP32AI/.venv/bin/python
URL=https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m/resolve/main/pixel-art-16x16-1.4m.zip

mkdir -p data/atlas
if [ ! -f data/atlas/tokens.npy ]; then
    echo "downloading the Pixel Art Atlas (259 MB)..."
    curl -L --fail -o data/atlas/atlas.zip "$URL"
    unzip -oq data/atlas/atlas.zip -d data/atlas -x banner.png
    rm data/atlas/atlas.zip
fi
$PY build_sprites_all.py data/atlas palette32.npy "$ESP32AI/data/sprites-all"
$PY build_sprites.py data/atlas palette32.npy "$ESP32AI/data/sprites32"
