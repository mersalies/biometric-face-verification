"""
Проверка модели на снимках реального пользователя с веб-камеры.

Регистрация: первые N снимков одной сессии (по умолчанию 27.08) -> шаблон.
Проверка по правилу «m из n» на:
  - снимках пользователя той же сессии и других дней;
  - снимках других людей (impostor);
  - атаках предъявления (фото лица на экране телефона).
Пороги берутся из оценки этой же модели на LFW (metrics.json): FAR 1%, FAR 10%, EER.

Пример:
  python test_user.py --arch stronger --weights models/face_model_epoch_20.pth --mode legacy \
      --metrics results/lfw_legacy/metrics.json --out results/user_stronger.json
"""
import argparse
import glob
import json
import os

import torch
from PIL import Image
from scipy.stats import beta

from model import ARCHS
from preprocess import make_mtcnn, to_image
from setting import transform

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DEFAULT_DATA = os.path.expanduser('~/VS Code/Project Python/face project/data')


def clopper_pearson(k, n, conf=0.95):
    """Точный 95%-й доверительный интервал для доли k/n. На малой выборке он широкий:
    31 из 31 даёт [88.8%, 100%], 0 из 21 даёт [0%, 16.1%]."""
    a = 1 - conf
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


@torch.no_grad()
def embed_photos(paths, mtcnn, model, mode):
    embs, fta = [], 0
    for p in paths:
        face = mtcnn(Image.open(p).convert('RGB'))
        if face is None:
            fta += 1
            continue
        x = transform(to_image(face, mode)).unsqueeze(0).to(DEVICE)
        embs.append(torch.nn.functional.normalize(model(x), dim=1).cpu())
    return (torch.cat(embs) if embs else torch.empty(0, 1)), fta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arch', choices=sorted(ARCHS), required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--mode', choices=['legacy', 'fixed'], required=True)
    ap.add_argument('--metrics', required=True, help='metrics.json этой модели на LFW')
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--enroll-session', default='20260827')
    ap.add_argument('--n-enroll', type=int, default=10)
    ap.add_argument('--min-matches', type=int, default=3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    m = json.load(open(a.metrics))
    key = os.path.splitext(os.path.basename(a.weights))[0]
    lm = m[key]
    thresholds = {
        'FAR 0.1%': lm['tar_at_far']['0.001']['threshold'],
        'FAR 1%': lm['tar_at_far']['0.01']['threshold'],
        'FAR 10%': lm['tar_at_far']['0.1']['threshold'],
        'EER': lm['eer_threshold'],
    }

    live = sorted(glob.glob(f'{a.data}/live/*.jpg'))
    session = [f for f in live if f'_{a.enroll_session}' in f]
    enroll = session[:a.n_enroll]
    groups = {
        'вы, тот же день': session[a.n_enroll:],
        'вы, другие дни': [f for f in live if f'_{a.enroll_session}' not in f],
        'чужие': sorted(glob.glob(f'{a.data}/impostor/*.jpg')),
        'фото на телефоне': sorted(glob.glob(f'{a.data}/attacks/*/*.jpg')),
    }

    model = ARCHS[a.arch]().to(DEVICE)
    model.load_state_dict(torch.load(a.weights, map_location=DEVICE, weights_only=True))
    model.eval()
    mtcnn = make_mtcnn(DEVICE)

    T, fta = embed_photos(enroll, mtcnn, model, a.mode)
    print(f'{key} [{a.mode}]: шаблон {len(T)} из {len(enroll)} снимков')
    res = {'model': key, 'arch': a.arch, 'mode': a.mode, 'thresholds': thresholds,
           'n_template': len(T), 'groups': {}}
    for name, paths in groups.items():
        E, fta = embed_photos(paths, mtcnn, model, a.mode)
        d = torch.cdist(E, T) ** 2
        g = {'n': len(paths), 'fta': fta, 'median_min_dist': float(d.min(1).values.median())}
        for tn, t in thresholds.items():
            k = int(((d < t).sum(1) >= a.min_matches).sum())
            g[f'accept@{tn}'] = k / len(E)
            g[f'accept_ci95@{tn}'] = clopper_pearson(k, len(E))
        res['groups'][name] = g
        print(f'  {name:18s} n={len(paths):2d} FTA={fta} мед. d={g["median_min_dist"]:.3f} | '
              + ' | '.join(f'{tn}: {g[f"accept@{tn}"]:.0%} '
                           f'[{g[f"accept_ci95@{tn}"][0]:.0%}; {g[f"accept_ci95@{tn}"][1]:.0%}]'
                           for tn in thresholds))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
