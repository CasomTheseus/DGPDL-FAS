#!/bin/bash
set -e

GPU_IDS='0'
DATASET=dg_data

# Change this to your CASIA-FAS-Dataset root.
DATA=${DATA:-./path_data}
OUTPUT=${OUTPUT:-./CMI-O-macos}

# ICMO: CASIA_FASD-MSU_MFSD-ReplayAttack@OULU_NPU
# SCW:  CASIA_CeFA-CASIA_SURF@IDIAP_WMCA
# DKMH: CASIA_SuHiFiMask-3DMask-CASIA_HiFiMask@HKBUv2
PROTOCOL=${PROTOCOL:-CASIA_FASD-MSU_MFSD-ReplayAttack@OULU_NPU}
TRAINER=DGPDL

# Use vit_b1_l8_n2_macos_smoke for a quick one-epoch sanity check.
# Use vit_b1_l8_n2 for the full reproduction attempt.
CFG=${CFG:-vit_b1_l8_n2_macos_smoke}

PREPROCESS=${PREPROCESS:-resize_crop_rotate_flip_ColorJitter}
SEED=${SEED:-1}

DIR=${OUTPUT}/${TRAINER}/${CFG}/${PROTOCOL}/seed${SEED}

python train.py \
  --gpu_ids ${GPU_IDS} \
  --root ${DATA} \
  --protocol ${PROTOCOL} \
  --preprocess ${PREPROCESS} \
  --seed ${SEED} \
  --trainer ${TRAINER} \
  --dataset-config-file configs/datasets/${DATASET}.yaml \
  --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
  --output-dir ${DIR}
