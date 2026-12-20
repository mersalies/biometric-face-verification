"""
Правило принятия решения:

  D(x, T_u) = 1[ sum_k 1[ ||f(x) - t_k||^2 < tau ] >= m ],

где T_u = {t_1..t_n} - шаблон пользователя (эмбеддинги снимков при регистрации),
tau - порог на квадрат расстояния, m - сколько эталонов должно совпасть.
"""
import os

import torch

from setting import MIN_MATCHES, THRESHOLD


def sq_distance(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    """Квадрат евклидова расстояния между нормированными эмбеддингами, d in [0, 4]."""
    return float(((emb1.view(-1) - emb2.view(-1)) ** 2).sum())


def load_template(template_dir: str) -> list:
    files = sorted(f for f in os.listdir(template_dir) if f.endswith('.pt'))
    return [torch.load(os.path.join(template_dir, f), map_location='cpu', weights_only=True) for f in files]


def verify(embedding: torch.Tensor, template: list, threshold: float = THRESHOLD,
           min_matches: int = MIN_MATCHES) -> dict:
    """Возвращает решение и подробности (расстояния, число совпадений)."""
    if not template:
        raise ValueError('Шаблон пуст: сначала зарегистрируйте пользователя')
    dists = [sq_distance(embedding, t) for t in template]
    m = min(min_matches, len(template))       # при n < m требуем совпадения всех эталонов
    matches = sum(d < threshold for d in dists)
    return {
        'accepted': matches >= m,
        'matches': matches,
        'required': m,
        'n_template': len(template),
        'min_distance': min(dists),
        'distances': dists,
        'threshold': threshold,
    }
