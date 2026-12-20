"""
Детекция и выравнивание лиц (MTCNN) с сохранением кропов на диск.

Два режима:
  fixed  - корректный кроп 160x160 в uint8 (как и должно быть);
  legacy - воспроизводит ошибку исходного obrabotka_face.py: кроп сохранялся
           через to_pil_image() поверх уже стандартизованного тензора
           ((x - 127.5) / 128, диапазон [-1, 1]); отрицательные значения
           переполняют uint8 и картинка искажается. Веса models/*.pth обучены
           именно на таких кропах, поэтому для их честной оценки нужен legacy.

Если MTCNN не находит лицо, по ГОСТ Р ИСО/МЭК 19795-1 это отказ получения
образца (FTA). При --fallback вместо пропуска берётся центральный кроп
(нужно для протокола LFW, где каждая пара должна получить оценку).

Пример:
  python preprocess.py data/raw/lfw data/processed/legacy/lfw --mode legacy --fallback
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm

IMG_EXT = ('.jpg', '.jpeg', '.png')
IMAGE_SIZE = 160
MARGIN = 20


def make_mtcnn(device=None, image_size=IMAGE_SIZE, margin=MARGIN):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    # post_process=False: получаем пиксели 0..255, стандартизацию делаем сами.
    # center_weighted_size: из нескольких лиц берётся крупное И близкое к центру кадра.
    # По умолчанию MTCNN берёт самое крупное, и на LFW это часто обрезанное лицо соседа
    # у края кадра (~5% «своих» пар получали искажённый кроп).
    return MTCNN(image_size=image_size, margin=margin, post_process=False,
                 selection_method='center_weighted_size', device=device)


def to_image(face: torch.Tensor, mode: str) -> Image.Image:
    """face: тензор 3xHxW со значениями 0..255 (выход MTCNN без post_process)."""
    face = face.detach().cpu()
    if mode == 'legacy':
        standardized = (face - 127.5) / 128.0   # fixed_image_standardization из facenet_pytorch
        return to_pil_image(standardized)        # та же ошибка, что в исходном коде
    return Image.fromarray(face.round().clamp(0, 255).byte().permute(1, 2, 0).numpy())


def center_crop(img: Image.Image, mode: str, frac: float = 0.56) -> Image.Image:
    """Запасной кроп для случаев FTA: центральный квадрат, масштабированный до 160."""
    w, h = img.size
    s = int(min(w, h) * frac)
    left, top = (w - s) // 2, (h - s) // 2
    crop = img.crop((left, top, left + s, top + s)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    face = torch.from_numpy(np.asarray(crop, dtype=np.float32).copy()).permute(2, 0, 1)
    return to_image(face, mode)


def list_images(raw_dir):
    """Возвращает пары (путь к исходнику, относительный путь person/img)."""
    items = []
    for person in sorted(os.listdir(raw_dir)):
        pdir = os.path.join(raw_dir, person)
        if not os.path.isdir(pdir):
            continue
        for name in sorted(os.listdir(pdir)):
            if name.lower().endswith(IMG_EXT):
                items.append((os.path.join(pdir, name), os.path.join(person, name)))
    return items


def preprocess_dir(raw_dir, out_dir, mode='fixed', fallback=False, batch_size=32, device=None):
    """Обрабатывает raw_dir/person/img -> out_dir/person/img.png. Возвращает статистику."""
    assert mode in ('fixed', 'legacy')
    mtcnn = make_mtcnn(device)
    items = list_images(raw_dir)
    todo = [(src, rel) for src, rel in items
            if not os.path.exists(os.path.join(out_dir, os.path.splitext(rel)[0] + '.png'))]

    # MTCNN умеет батч только для картинок одного размера: группируем по размеру
    by_size = defaultdict(list)
    for src, rel in todo:
        with Image.open(src) as im:
            by_size[im.size].append((src, rel))

    fta = []
    pbar = tqdm(total=len(todo), desc=f'MTCNN [{mode}] {os.path.basename(raw_dir.rstrip("/"))}')
    for group in by_size.values():
        for i in range(0, len(group), batch_size):
            chunk = group[i:i + batch_size]
            imgs = [Image.open(src).convert('RGB') for src, _ in chunk]
            try:
                faces = mtcnn(imgs)
            except ValueError:
                # facenet-pytorch + numpy>=1.24 падает на батче, где у части снимков
                # нет лица (неоднородный массив рамок) -> обрабатываем по одному
                faces = [mtcnn(im) for im in imgs]
            for (src, rel), img, face in zip(chunk, imgs, faces):
                dst = os.path.join(out_dir, os.path.splitext(rel)[0] + '.png')
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if face is None:
                    fta.append(rel)
                    if not fallback:
                        continue
                    out = center_crop(img, mode)
                else:
                    out = to_image(face, mode)
                out.save(dst)
            pbar.update(len(chunk))
    pbar.close()

    stats_path = os.path.join(out_dir, 'preprocess_stats.json')
    old = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            old = json.load(f)
    all_fta = sorted(set(old.get('fta_files', [])) | set(fta))
    stats = {
        'mode': mode,
        'fallback_center_crop': fallback,
        'total_images': len(items),
        'fta_count': len(all_fta),
        'fta_rate': len(all_fta) / max(len(items), 1),
        'fta_files': all_fta,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(stats_path, 'w') as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(f'Готово: {len(items)} изображений, FTA = {len(all_fta)} ({stats["fta_rate"]:.2%})')
    return stats


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('raw_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--mode', choices=['fixed', 'legacy'], default='fixed')
    ap.add_argument('--fallback', action='store_true', help='центральный кроп вместо пропуска при FTA')
    ap.add_argument('--batch-size', type=int, default=32)
    a = ap.parse_args()
    preprocess_dir(a.raw_dir, a.out_dir, a.mode, a.fallback, a.batch_size)
