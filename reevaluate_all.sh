#!/usr/bin/env bash
# Пересчёт всех кропов и всех оценок без обучения (после изменения предобработки).
set -euo pipefail
cd "$(dirname "$0")"
P=".venv/bin/python -W ignore"

for m in legacy fixed; do
  for s in vggface2_sub digiface_sub; do
    $P preprocess.py data/raw/$s data/processed/$m/$s --mode $m 2>&1 | tail -1
  done
  $P preprocess.py data/raw/lfw data/processed/$m/lfw --mode $m --fallback --batch-size 64 2>&1 | tail -1
done

for m in legacy fixed; do
  for s in vggface2_sub digiface_sub; do
    $P evaluate_model.py --weights models/face_model_epoch_{5,10,15,20}.pth \
       --data data/processed/$m/$s --out results/${s}_$m > /dev/null 2>&1
  done
  $P evaluate_model.py --weights models/face_model_epoch_{5,10,15,20}.pth \
     --lfw data/processed/$m/lfw --pairs data/raw/pairs.txt --out results/lfw_$m > /dev/null 2>&1
  $P evaluate_model.py --arch v1 --weights models/v1_face_model.pth \
     --lfw data/processed/$m/lfw --pairs data/raw/pairs.txt --out results/lfw_v1_$m > /dev/null 2>&1
done
$P evaluate_model.py --arch facenet --weights models/facenet_vggface2.pth \
   --lfw data/processed/fixed/lfw --pairs data/raw/pairs.txt --out results/lfw_facenet_fixed > /dev/null 2>&1
$P summarize.py
echo "готово"
