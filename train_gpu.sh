#!/usr/bin/env bash
# Полный цикл переобучения на GPU:
#   1) подвыборка обучающих данных из локальных архивов (VGGFace2 + DigiFace-1M, ~82 тыс. снимков);
#   2) корректные кропы лиц MTCNN (режим fixed, без ошибки to_pil_image);
#   3) обучение ResNet-34 с batch hard Triplet Loss;
#   4) оценка на LFW (6000 пар, 10 фолдов) и сводная таблица.
#
# Запуск:              ./train_gpu.sh
# Продолжить после Ctrl+C / выключения:  RESUME=1 ./train_gpu.sh
# Параметры через переменные окружения (значения по умолчанию ниже), например:
#   EPOCHS=40 RUN=resnet34_e40 ./train_gpu.sh
#   ARCH=stronger RUN=stronger_bh ./train_gpu.sh
# Любые дополнительные аргументы передаются в train.py:  ./train_gpu.sh --lr 1e-4 --K 6
set -euo pipefail
cd "$(dirname "$0")"

P=.venv/bin/python
ARCH=${ARCH:-resnet34}
EPOCHS=${EPOCHS:-30}
RUN=${RUN:-${ARCH}_bh}
DATASETS=${DATASETS:-"$HOME/VS Code/Project Python/datasets"}
VGG_PER_PERSON=${VGG_PER_PERSON:-100}     # 480 человек x 100 = 48 тыс. снимков
DIGI_PER_PERSON=${DIGI_PER_PERSON:-17}    # 2000 человек x 17 = 34 тыс. снимков
RESUME_FLAG=""
[[ "${RESUME:-0}" == "1" ]] && RESUME_FLAG="--resume"

[[ -x $P ]] || { echo "Нет окружения $P, см. README_ЗАПУСК.md"; exit 1; }
$P -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "CUDA недоступна: обучение на CPU займёт сутки. Проверьте драйвер NVIDIA."; exit 1; }

mkdir -p "runs/$RUN"
LOG="runs/$RUN/train.log"
echo "=== $(date '+%F %T') | ARCH=$ARCH EPOCHS=$EPOCHS RUN=$RUN $RESUME_FLAG $*" | tee -a "$LOG"

echo "--- 1/4 Подвыборка обучающих данных"
$P prepare_subset.py "$DATASETS/train.zip" data/raw/train_vgg \
   --persons 100000 --per-person "$VGG_PER_PERSON" --seed 1
$P prepare_subset.py "$DATASETS/subjects_2000-3999_72_imgs.zip" data/raw/train_digi \
   --persons 100000 --per-person "$DIGI_PER_PERSON" --seed 1

echo "--- 2/4 Кропы лиц MTCNN (fixed); уже готовые файлы пропускаются"
$P -W ignore preprocess.py data/raw/train_vgg  data/processed/fixed/train_vgg  --mode fixed --batch-size 64
$P -W ignore preprocess.py data/raw/train_digi data/processed/fixed/train_digi --mode fixed --batch-size 64
$P -W ignore preprocess.py data/raw/lfw        data/processed/fixed/lfw        --mode fixed --fallback --batch-size 64

echo "--- 3/4 Обучение (лог: $LOG)"
$P -W ignore train.py \
   --data data/processed/fixed/train_vgg data/processed/fixed/train_digi \
   --arch "$ARCH" --epochs "$EPOCHS" --out "runs/$RUN" $RESUME_FLAG "$@"

echo "--- 4/4 Оценка на LFW"
$P -W ignore evaluate_model.py --arch "$ARCH" \
   --weights "runs/$RUN/best.pth" "runs/$RUN/last.pth" \
   --lfw data/processed/fixed/lfw --pairs data/raw/pairs.txt \
   --out "results/lfw_retrained_$RUN" 2>&1 | grep -vE 'it/s' | tee -a "$LOG"
$P summarize.py

$P - "$RUN" <<'EOF'
import json, sys
run = sys.argv[1]
m = json.load(open(f'results/lfw_retrained_{run}/metrics.json'))['best']
t = m['tar_at_far']['0.1']
print(f"\nLFW (best.pth): точность {m['lfw_10fold']['accuracy_mean']:.2%} ± {m['lfw_10fold']['accuracy_std']:.2%}, "
      f"AUC {m['auc']:.4f}, EER {m['eer']:.2%}")
print(f"Для main.py впишите в setting.py: MODEL_ARCH = '{json.load(open(f'runs/{run}/config.json'))['arch']}', "
      f"MODEL_PATH = 'runs/{run}/best.pth', PREPROCESS_MODE = 'fixed', "
      f"THRESHOLD = {t['threshold']:.3f}  (FAR 10%, TAR {t['tar']:.0%} на LFW)")
EOF
echo "=== $(date '+%F %T') готово" | tee -a "$LOG"
