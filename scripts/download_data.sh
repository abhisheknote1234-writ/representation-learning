#!/usr/bin/env bash
# =============================================================================
# scripts/download_data.sh
# ------------------------
# ROD (Real-Time Obstacle Detection) dataset setup.
#
# The ROD dataset (24,326 images, 25 classes, YOLO-format annotations)
# should be placed at data/ROD/ with this structure:
#
#   data/ROD/
#   ├── images/
#   │   ├── train/    (19,186 images)
#   │   ├── val/      (3,511 images)
#   │   └── test/     (1,629 images)
#   ├── labels/
#   │   ├── train/    (matching .txt files)
#   │   ├── val/
#   │   └── test/
#   └── data.yaml
#
# Usage:
#   chmod +x scripts/download_data.sh
#   ./scripts/download_data.sh [--data_dir data/ROD]
# =============================================================================

set -euo pipefail

DATA_DIR="data/ROD"
while [[ $# -gt 0 ]]; do
  case $1 in
    --data_dir) DATA_DIR="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

echo "================================================================"
echo " ROD Dataset Setup"
echo " Target directory: $DATA_DIR"
echo "================================================================"

mkdir -p "$DATA_DIR"

# ── Check if already set up ───────────────────────────────────────────────
if [[ -f "$DATA_DIR/data.yaml" ]]; then
  N_TRAIN=$(find "$DATA_DIR/images/train" -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
  echo "Found $N_TRAIN training images in $DATA_DIR"
  if [[ "$N_TRAIN" -gt 1000 ]]; then
    echo "Dataset appears to be set up. Exiting."
    exit 0
  fi
fi

echo ""
echo "The ROD dataset is available from Roboflow or the original authors."
echo "Please download manually and place at: $DATA_DIR"
echo ""
echo "Option 1 — Roboflow (requires account):"
echo "  pip install roboflow"
echo "  python -c \""
echo "  from roboflow import Roboflow"
echo "  rf = Roboflow(api_key='YOUR_API_KEY')"
echo "  project = rf.workspace('YOUR_WORKSPACE').project('rod-dataset')"
echo "  dataset = project.version(1).download('yolov5', location='$DATA_DIR')"
echo "  \""
echo ""
echo "Option 2 — Manual download:"
echo "  1. Download from the dataset source"
echo "  2. Extract to $DATA_DIR/"
echo "  3. Ensure the directory has images/ and labels/ subdirectories"
echo "  4. Run: python scripts/verify_dataset.py to validate the setup"
echo ""

# ── Create data.yaml template if not exists ───────────────────────────────
if [[ ! -f "$DATA_DIR/data.yaml" ]]; then
  cat > "$DATA_DIR/data.yaml" << 'EOF'
# ROD Dataset - YOLO format
path: data/ROD
train: images/train
val: images/val
test: images/test

nc: 25
names:
  - Car
  - Bus
  - Truck
  - Motorcycle
  - Bike
  - Person
  - Dog
  - Building
  - Tree
  - Stairs
  - Manhole
  - Guard Rail
  - Pedestrian Crosswalk
  - Road
  - Dustbin
  - Bench
  - Chair
  - Plant Pot
  - Electrical Pole
  - Electrical Box
  - Bicycle Rack
  - Traffic Cone
  - Traffic Barrel
  - Traffic Sign
  - Fire Hydrant
EOF
  echo "Created data.yaml template at $DATA_DIR/data.yaml"
fi

# ── Create directory structure ────────────────────────────────────────────
for SPLIT in train val test; do
  mkdir -p "$DATA_DIR/images/$SPLIT"
  mkdir -p "$DATA_DIR/labels/$SPLIT"
done

echo ""
echo "Directory structure created:"
tree "$DATA_DIR" 2>/dev/null || find "$DATA_DIR" -type d | head -20

echo ""
echo "Next steps:"
echo "  1. Place images in $DATA_DIR/images/{train,val,test}/"
echo "  2. Place YOLO labels in $DATA_DIR/labels/{train,val,test}/"
echo "  3. Verify with: python scripts/verify_dataset.py"
