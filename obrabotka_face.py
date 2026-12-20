"""
Получение эмбеддинга лица: MTCNN -> кроп 160x160 -> модель -> вектор на единичной сфере.

Кроп готовится тем же способом, что и при обучении весов (setting.PREPROCESS_MODE),
иначе расстояния при верификации не совпадут с расстояниями из оценки.
"""
import os

import torch
from PIL import Image
from tqdm import tqdm

from model import ARCHS
from preprocess import make_mtcnn, preprocess_dir, to_image
from setting import EMBEDDING_SIZE, MODEL_ARCH, MODEL_PATH, PREPROCESS_MODE, transform

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

_mtcnn = None
_model = None


def get_mtcnn():
    global _mtcnn
    if _mtcnn is None:
        _mtcnn = make_mtcnn(device)
    return _mtcnn


def get_model(weights_path=MODEL_PATH):
    global _model
    if _model is None:
        _model = ARCHS[MODEL_ARCH](embedding_size=EMBEDDING_SIZE).to(device)
        _model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        _model.eval()
    return _model


@torch.no_grad()
def embed_crop(crop: Image.Image) -> torch.Tensor:
    """Эмбеддинг уже вырезанного лица 160x160. Возвращает тензор (1, 128)."""
    x = transform(crop.convert('RGB')).unsqueeze(0).to(device)
    return get_model()(x).cpu()


def get_face_embedding(img: Image.Image, mode: str = PREPROCESS_MODE):
    """Находит лицо на снимке и возвращает эмбеддинг (1, 128) или None, если лица нет."""
    face = get_mtcnn()(img.convert('RGB'))
    if face is None:
        return None
    return embed_crop(to_image(face, mode))


def process_face_dataset(raw_dir: str, out_dir: str, mode: str = PREPROCESS_MODE):
    """raw_dir/person/img -> out_dir/person/img.png (кропы лиц)."""
    return preprocess_dir(raw_dir, out_dir, mode=mode)


def generation_embedding(raw_dir: str, out_dir: str):
    """
    Строит эмбеддинги для всех фотографий в raw_dir и сохраняет их в out_dir/*.pt.
    На каждой фотографии сначала ищется лицо; снимки без лица пропускаются.
    """
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for filename in tqdm(sorted(os.listdir(raw_dir)), desc='Эмбеддинги шаблона'):
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        emb = get_face_embedding(Image.open(os.path.join(raw_dir, filename)))
        if emb is None:
            print(f'Лицо не найдено: {filename}, снимок пропущен')
            continue
        torch.save(emb, os.path.join(out_dir, os.path.splitext(filename)[0] + '.pt'))
        saved += 1
    print(f'Сохранено эмбеддингов: {saved} -> {out_dir}')
    return saved
