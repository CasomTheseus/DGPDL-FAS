#!/bin/bash
# custom config

GPU_IDS='0'
DATASET=dg_data

DATA=./path_data
OUTPUT=./CMI-O

# ICMO: CASIA_FASD-MSU_MFSD-ReplayAttack@OULU_NPU
# SCW:  CASIA_CeFA-CASIA_SURF@IDIAP_WMCA
# DKMH: CASIA_SuHiFiMask-3DMask-CASIA_HiFiMask@HKBUv2
PROTOCOL=CASIA_FASD-MSU_MFSD-ReplayAttack@OULU_NPU
TRAINER=DGPDL  # CoCoOp DGPDL

CFG=vit_b1_l8_n2

PREPROCESS=resize_crop_rotate_flip_ColorJitter

for SEED in 1
do
    DIR=${OUTPUT}/${TRAINER}/${CFG}/${PROTOCOL}/seed${SEED}
    # if [ -d "$DIR" ]; then
    #     echo "Oops! The results exist at ${DIR} (so skip this job)"
    # else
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
    # --eval-only
    # fi
done
