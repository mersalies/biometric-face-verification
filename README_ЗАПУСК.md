# Запуск и воспроизведение результатов

## Окружение

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps facenet-pytorch==2.6.0
```

Проверено: RTX 3050 Laptop (4 ГБ), CUDA 12.4, torch 2.5.1.

## Данные

| Набор | Откуда | Куда |
|---|---|---|
| LFW + pairs.txt | figshare (зеркало sklearn): `ndownloader.figshare.com/files/5976018`, `.../5976006` | `data/raw/lfw`, `data/raw/pairs.txt` |
| VGGFace2 (часть, 480 чел.) | `~/VS Code/Project Python/datasets/train.zip` | подвыборка через `prepare_subset.py` |
| DigiFace-1M (id 2000–3999) | `~/VS Code/Project Python/datasets/subjects_2000-3999_72_imgs.zip` | подвыборка через `prepare_subset.py` |

## Порядок запуска

```bash
P=.venv/bin/python
# 1. Кропы лиц (MTCNN). legacy = как при обучении весов, fixed = корректно
$P preprocess.py data/raw/lfw data/processed/legacy/lfw --mode legacy --fallback
# 2. Оценка без обучения
$P evaluate_model.py --weights models/face_model_epoch_{5,10,15,20}.pth \
   --lfw data/processed/legacy/lfw --pairs data/raw/pairs.txt --out results/lfw_legacy
$P evaluate_model.py --arch v1 --weights models/v1_face_model.pth \
   --lfw data/processed/legacy/lfw --pairs data/raw/pairs.txt --out results/lfw_v1_legacy
# 3. Сводная таблица
$P summarize.py
# 4. Программа верификации
$P main.py enroll alex --photos photos/alex
$P main.py verify alex --image test.jpg
```

## Переобучение на GPU

```bash
./train_gpu.sh                    # полный цикл, ~1,5–2 ч на RTX 3050
RESUME=1 ./train_gpu.sh           # продолжить после прерывания
EPOCHS=40 RUN=resnet34_e40 ./train_gpu.sh --lr 1e-4   # свои параметры
```

Что делает скрипт:
1. Берёт ~82 тыс. снимков: VGGFace2 (480 человек × 100) и DigiFace-1M (2000 × 17).
2. Строит корректные кропы MTCNN (`fixed`).
3. Обучает ResNet-34 (3/4/6/3 блока, d = 128) с batch hard Triplet Loss:
   батч P = 32 человека × K = 4 снимка, α = 0,2, AdamW, lr 3e-4, warmup и косинусное затухание, AMP.
   Разбиение 80/20 по людям, лучшая эпоха выбирается по EER валидации, LFW в выборе не участвует.
4. Считает метрики на LFW, записывает `results/lfw_retrained_<RUN>/` и печатает строки для `setting.py`.

Результаты: `runs/<RUN>/` (`best.pth`, `last.pth`, `history.json`, `training_curves.png`,
`train.log`, `split.json`, `config.json`).

**Важно:** у ResNet-34 перед L2-нормировкой стоит BatchNorm1d. Без него у случайно
инициализированной сети все эмбеддинги лежат почти в одной точке сферы (d ≈ 0,06), и batch hard
за одну эпоху схлопывает модель в f(x) = const: проверено, потеря застревает на α. Это
практическое подтверждение риска, о котором сказано в теории.

## Файлы

| Файл | Что делает |
|---|---|
| `preprocess.py` | MTCNN → кроп 160×160, режимы `legacy`/`fixed`, учёт FTA |
| `metrics.py` | FAR/FRR, ROC, AUC, EER, TAR@FAR, порог τ*, протокол LFW 10-fold |
| `evaluate_model.py` | эмбеддинги, расстояния d = ‖f(x₁) − f(x₂)‖², метрики, графики |
| `summarize.py` | сводка всех экспериментов в `results/summary_all.csv` |
| `prepare_subset.py` | подвыборка людей из zip-архива |
| `main.py` | программа: регистрация и проверка пользователя |
| `verifecations.py` | правило решения «m из n» |
| `obrabotka_face.py` | снимок → эмбеддинг |
| `model.py` | `StrongerFaceModel` (старые веса), `Face_model` (v1), `ResNet34Face` (по теории) |
| `loss.py` | `BatchHardTripletLoss` (batch hard, α = 0,2), старый `TripletLoss` |
| `train.py` | обучение: PK-батчи, аугментация, валидация, ранняя остановка, `--resume` |
| `train_gpu.sh` | полный цикл переобучения и оценки |

## Найденные ошибки исходного кода

1. **Испорченные обучающие кропы.** `to_pil_image(mtcnn(img))`: MTCNN отдаёт тензор,
   уже приведённый к [−1, 1], и при переводе в uint8 отрицательные значения переполняются.
   Модель обучалась на искажённых изображениях. Режим `legacy` воспроизводит это для
   оценки существующих весов, а `fixed` нужен для нового обучения.
2. `evaluate_model.py` импортировал несуществующий `Face_model`.
3. `main.py` содержал мусорную строку и не запускался (так и в репозитории на GitHub).
4. `generation_embedding` подавал в модель кадр без нормализации и без поиска лица.
5. В `verifecations.py` порог 0.4 брался для обычного расстояния, а не для квадрата, и не был обоснован.
6. **Выбор лица в MTCNN.** По умолчанию MTCNN берёт самое крупное лицо в кадре. На LFW это часто
   обрезанное лицо соседа у края, и около 5% «своих» пар получали искажённый кроп. Теперь лицо
   выбирается с учётом близости к центру (`selection_method='center_weighted_size'`).
   Старые результаты лежат в `results_old_largest/` и `data/processed_old_largest/`, их можно удалить.

## Ориентир: предобученная FaceNet

`models/facenet_vggface2.pth` — InceptionResnetV1 из facenet-pytorch, обученная на полном VGGFace2
(3,3 млн снимков). Это не наша модель: она нужна как верхняя граница, чтобы показать, сколько
даёт объём данных.

```bash
$P evaluate_model.py --arch facenet --weights models/facenet_vggface2.pth \
   --lfw data/processed/fixed/lfw --pairs data/raw/pairs.txt --out results/lfw_facenet_fixed
$P test_user.py --arch facenet --weights models/facenet_vggface2.pth --mode fixed \
   --metrics results/lfw_facenet_fixed/metrics.json --out results/user_facenet.json
```

`reevaluate_all.sh` пересчитывает все кропы и оценки без обучения.
