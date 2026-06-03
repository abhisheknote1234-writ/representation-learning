#!/usr/bin/env bash
# =============================================================================
# scripts/run_all_eval.sh
# -----------------------
# One-shot full evaluation script.
# Runs every evaluation and analysis module for both SimCLR and MAE.
#
# Usage:
#   chmod +x scripts/run_all_eval.sh
#   ./scripts/run_all_eval.sh \
#       --simclr_ckpt checkpoints/simclr/best.pt \
#       --mae_ckpt    checkpoints/mae/best.pt \
#       --config      configs/eval.yaml
#
# Optional flags:
#   --skip_training    Skip embedding extraction (use cached .npy files)
#   --gpu_id N         Set CUDA_VISIBLE_DEVICES=N (default: 0)
# =============================================================================

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────
SIMCLR_CKPT="checkpoints/simclr/best.pt"
MAE_CKPT="checkpoints/mae/best.pt"
CONFIG="configs/eval.yaml"
GPU_ID=0
SKIP_EXTRACT=false

# ── Parse args ────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --simclr_ckpt) SIMCLR_CKPT="$2"; shift 2;;
    --mae_ckpt)    MAE_CKPT="$2";    shift 2;;
    --config)      CONFIG="$2";      shift 2;;
    --gpu_id)      GPU_ID="$2";      shift 2;;
    --skip_extract) SKIP_EXTRACT=true; shift;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

export CUDA_VISIBLE_DEVICES=$GPU_ID

echo "================================================================"
echo " SSL-ROD Full Evaluation"
echo " SimCLR checkpoint : $SIMCLR_CKPT"
echo " MAE checkpoint    : $MAE_CKPT"
echo " Config            : $CONFIG"
echo " GPU               : $GPU_ID"
echo "================================================================"
echo ""

# ── Helper: run if checkpoint exists ──────────────────────────────────────
run_if_exists() {
  local ckpt="$1"
  local model_type="$2"
  local script="$3"
  shift 3
  if [[ ! -f "$ckpt" ]]; then
    echo "[SKIP] Checkpoint not found: $ckpt"
    return
  fi
  echo ">> $script --model_type $model_type"
  python "$script" --config "$CONFIG" --checkpoint "$ckpt" --model_type "$model_type" "$@"
}

# ── 1. Extract embeddings ─────────────────────────────────────────────────
if [[ "$SKIP_EXTRACT" == false ]]; then
  echo "================================================================"
  echo " STEP 1: Extract embeddings"
  echo "================================================================"
  for CKPT in "$SIMCLR_CKPT" "$MAE_CKPT"; do
    if [[ -f "$CKPT" ]]; then
      MODEL=$(echo "$CKPT" | grep -o 'simclr\|mae\|hybrid' | head -1)
      echo ">> Extracting $MODEL embeddings..."
      python scripts/extract_embeddings.py \
        --config "$CONFIG" \
        --checkpoint "$CKPT" \
        --model_type "$MODEL"
    fi
  done
fi

# ── 2. Linear probe ───────────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 2: Linear probe"
echo "================================================================"
run_if_exists "$SIMCLR_CKPT" "simclr" "eval/linear_probe.py"
run_if_exists "$MAE_CKPT"    "mae"    "eval/linear_probe.py"

# ── 3. k-NN evaluation ───────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 3: k-NN evaluation"
echo "================================================================"
run_if_exists "$SIMCLR_CKPT" "simclr" "eval/knn_eval.py"
run_if_exists "$MAE_CKPT"    "mae"    "eval/knn_eval.py"

# ── 4. Clustering ─────────────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 4: k-Means clustering"
echo "================================================================"
run_if_exists "$SIMCLR_CKPT" "simclr" "eval/clustering.py"
run_if_exists "$MAE_CKPT"    "mae"    "eval/clustering.py"

# ── 5. Image retrieval ───────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 5: Image retrieval (FAISS)"
echo "================================================================"
run_if_exists "$SIMCLR_CKPT" "simclr" "eval/retrieval.py"
run_if_exists "$MAE_CKPT"    "mae"    "eval/retrieval.py"

# ── 6. Geometry metrics ───────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 6: Geometry metrics"
echo "================================================================"
run_if_exists "$SIMCLR_CKPT" "simclr" "eval/geometry.py"
run_if_exists "$MAE_CKPT"    "mae"    "eval/geometry.py"

# ── 7. Layer-wise probing (MAE only) ─────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 7: Layer-wise ViT probing (MAE)"
echo "================================================================"
if [[ -f "$MAE_CKPT" ]]; then
  python eval/layer_probe.py --config "$CONFIG" --checkpoint "$MAE_CKPT"
fi

# ── 8. UMAP visualisation ─────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 8: UMAP visualisation"
echo "================================================================"
python analysis/umap_viz.py \
  --config "$CONFIG" \
  --simclr_ckpt "$SIMCLR_CKPT" \
  --mae_ckpt "$MAE_CKPT" \
  --n_samples 5000 || echo "[WARN] UMAP failed (umap-learn installed?)"

# ── 9. Similarity heatmap ─────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 9: Class similarity heatmap"
echo "================================================================"
python analysis/similarity_heatmap.py \
  --config "$CONFIG" \
  --simclr_ckpt "$SIMCLR_CKPT" \
  --mae_ckpt "$MAE_CKPT" || echo "[WARN] Similarity heatmap failed"

# ── 10. Retrieval grid ───────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 10: Retrieval grid"
echo "================================================================"
run_if_exists "$SIMCLR_CKPT" "simclr" "analysis/retrieval_grid.py"
run_if_exists "$MAE_CKPT"    "mae"    "analysis/retrieval_grid.py"

# ── 11. MAE reconstruction grid ─────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 11: MAE reconstruction grid"
echo "================================================================"
if [[ -f "$MAE_CKPT" ]]; then
  python analysis/mae_reconstruction.py \
    --config "$CONFIG" --checkpoint "$MAE_CKPT"
fi

# ── 12. CKA heatmap ──────────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 12: CKA analysis"
echo "================================================================"
if [[ -f "$SIMCLR_CKPT" && -f "$MAE_CKPT" ]]; then
  python analysis/cka.py \
    --config "$CONFIG" \
    --simclr_ckpt "$SIMCLR_CKPT" \
    --mae_ckpt "$MAE_CKPT" || echo "[WARN] CKA failed"
fi

# ── 13. Long-tail analysis ───────────────────────────────────────────────
echo ""
echo "================================================================"
echo " STEP 13: Long-tail analysis"
echo "================================================================"
for MODEL_TYPE in simclr mae; do
  python analysis/longtail_analysis.py \
    --config "$CONFIG" \
    --results_dir results \
    --model_type "$MODEL_TYPE" || echo "[WARN] Long-tail for $MODEL_TYPE failed"
done

echo ""
echo "================================================================"
echo " All evaluations complete!"
echo " Results saved in: results/"
echo " Figures saved in: results/figures/"
echo "================================================================"
