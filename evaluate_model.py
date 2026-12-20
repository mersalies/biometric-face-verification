"""
Оценка модели верификации лиц без обучения.

Два источника пар:
  --data DIR        папка вида DIR/person/img.png (уже после preprocess.py);
                    берутся все пары изображений: «свои» и «чужие».
  --lfw DIR --pairs pairs.txt
                    стандартный протокол LFW: 6000 пар, 10 фолдов.

Расстояние - квадрат евклидовой нормы разности нормированных эмбеддингов,
d = ||f(x1) - f(x2)||^2 = 2 - 2cos(phi), d in [0, 4].

Пример:
  python evaluate_model.py --weights models/face_model_epoch_20.pth \
      --lfw data/processed/legacy/lfw --pairs data/raw/pairs.txt --out results/lfw_legacy
"""
import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from metrics import lfw_10fold, verification_metrics
from model import ARCHS
from setting import BATCH_SIZE, EMBEDDING_SIZE, transform

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class PathDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return transform(Image.open(self.paths[i]).convert('RGB'))


def load_model(weights_path, arch='stronger'):
    model = ARCHS[arch](embedding_size=EMBEDDING_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def embed(model, paths, batch_size=BATCH_SIZE * 4):
    loader = DataLoader(PathDataset(paths), batch_size=batch_size, shuffle=False, num_workers=4)
    out = [model(x.to(DEVICE)).cpu() for x in tqdm(loader, desc='Эмбеддинги', leave=False)]
    return torch.nn.functional.normalize(torch.cat(out), dim=1)


def sq_dist(a, b):
    return ((a - b) ** 2).sum(dim=1).numpy()


# ---------- источники пар ----------

def folder_pairs(root, max_per_person=None):
    """Все изображения из root/person/*; пары: все «свои» и все «чужие»."""
    paths, labels = [], []
    for pid, person in enumerate(sorted(os.listdir(root))):
        pdir = os.path.join(root, person)
        if not os.path.isdir(pdir):
            continue
        imgs = sorted(f for f in os.listdir(pdir) if f.endswith('.png'))[:max_per_person]
        paths += [os.path.join(pdir, f) for f in imgs]
        labels += [pid] * len(imgs)
    return paths, np.array(labels)


def all_pairs_distances(emb, labels):
    """Расстояния для всех пар i<j (на GPU, по блокам)."""
    e = emb.to(DEVICE)
    lab = torch.as_tensor(labels, device=DEVICE)
    d_all, s_all = [], []
    n = len(e)
    for i in range(0, n, 1024):
        blk = e[i:i + 1024]
        d = (2 - 2 * blk @ e.T).clamp_(min=0)
        rows = torch.arange(i, min(i + 1024, n), device=DEVICE)
        mask = rows[:, None] < torch.arange(n, device=DEVICE)[None, :]
        d_all.append(d[mask].cpu())
        s_all.append((lab[rows][:, None] == lab[None, :])[mask].cpu())
    return torch.cat(d_all).numpy(), torch.cat(s_all).numpy()


def read_lfw_pairs(pairs_file, lfw_dir):
    """pairs.txt: первая строка '10 300', далее по 300 «своих» и 300 «чужих» на фолд."""
    with open(pairs_file) as f:
        lines = [l.split() for l in f.read().strip().split('\n')]
    n_folds, n_per = map(int, lines[0])
    p = lambda name, k: os.path.join(lfw_dir, name, f'{name}_{int(k):04d}.png')
    a, b, same, folds = [], [], [], []
    for idx, row in enumerate(lines[1:]):
        if len(row) == 3:
            a.append(p(row[0], row[1])); b.append(p(row[0], row[2])); same.append(1)
        else:
            a.append(p(row[0], row[1])); b.append(p(row[2], row[3])); same.append(0)
        folds.append(idx // (2 * n_per))
    return a, b, np.array(same, bool), np.array(folds)


# ---------- графики ----------

def plot_roc(curves, out_path, title):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for name, (far, tar, _), m in curves:
        ax[0].plot(far, tar, label=f'{name}: AUC = {m["auc"]:.4f}')
        ax[1].semilogx(np.clip(far, 1e-5, 1), tar, label=f'{name}: EER = {m["eer"]:.2%}')
    ax[0].plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax[0].set(xlabel='FAR', ylabel='TAR = 1 - FRR', title=title)
    ax[1].set(xlabel='FAR (лог. шкала)', ylabel='TAR', title='ROC, область малых FAR')
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_hist(dist, same, m, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 4, 121)
    ax.hist(dist[same], bins=bins, density=True, alpha=0.6, label='«свои» (genuine)')
    ax.hist(dist[~same], bins=bins, density=True, alpha=0.6, label='«чужие» (impostor)')
    ax.axvline(m['eer_threshold'], color='k', ls='--', lw=1, label=f'порог EER = {m["eer_threshold"]:.3f}')
    op = m['operating_point']
    ax.axvline(op['tau_star'], color='r', ls=':', lw=1.2,
               label=f'τ* (FAR ≤ {op["eps"]:g}) = {op["tau_star"]:.3f}')
    ax.set(xlabel='d = ||f(x₁) − f(x₂)||²', ylabel='плотность', title=title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', nargs='+', required=True)
    ap.add_argument('--arch', choices=sorted(ARCHS), default='stronger',
                    help='stronger - текущая модель с остаточными блоками, v1 - первая неглубокая')
    ap.add_argument('--data', help='папка person/img.png')
    ap.add_argument('--max-per-person', type=int, default=None)
    ap.add_argument('--lfw', help='папка LFW после preprocess.py')
    ap.add_argument('--pairs', help='pairs.txt протокола LFW')
    ap.add_argument('--eps', type=float, default=1e-3, help='допустимый FAR для выбора τ*')
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', default=None)
    a = ap.parse_args()
    if not a.data and not (a.lfw and a.pairs):
        ap.error('нужен --data или --lfw вместе с --pairs')
    os.makedirs(a.out, exist_ok=True)
    title = a.title or os.path.basename(a.out.rstrip('/'))

    if a.lfw:
        pa, pb, same, folds = read_lfw_pairs(a.pairs, a.lfw)
        uniq = sorted(set(pa) | set(pb))
        missing = [p for p in uniq if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f'Нет {len(missing)} файлов, например {missing[:3]}')
        index = {p: i for i, p in enumerate(uniq)}
        ia, ib = np.array([index[p] for p in pa]), np.array([index[p] for p in pb])
        print(f'LFW: {len(same)} пар ({same.sum()} «своих»), {len(uniq)} изображений')
    else:
        paths, labels = folder_pairs(a.data, a.max_per_person)
        print(f'Папка {a.data}: {len(paths)} изображений, {len(set(labels))} человек')

    results, curves = {}, []
    for w in a.weights:
        name = os.path.splitext(os.path.basename(w))[0]
        print(f'\n=== {name} ===')
        model = load_model(w, a.arch)
        t0 = time.time()
        if a.lfw:
            emb = embed(model, uniq)
            dist = sq_dist(emb[ia], emb[ib])
            m, curve = verification_metrics(dist, same, eps=a.eps)
            m['lfw_10fold'] = lfw_10fold(dist, same, folds)
            s = same
        else:
            emb = embed(model, paths)
            dist, s = all_pairs_distances(emb, labels)
            m, curve = verification_metrics(dist, s, eps=a.eps)
        m['seconds'] = round(time.time() - t0, 1)
        m['weights'] = w
        results[name] = m
        curves.append((name, curve, m))
        plot_hist(dist, s, m, os.path.join(a.out, f'hist_{name}.png'), f'{title}: {name}')

        line = (f'AUC = {m["auc"]:.4f} | EER = {m["eer"]:.2%} | '
                + ' | '.join(f'TAR@FAR={k}: {v["tar"]:.2%}' for k, v in m['tar_at_far'].items()))
        if a.lfw:
            line += f' | LFW acc (10-fold) = {m["lfw_10fold"]["accuracy_mean"]:.2%} ± {m["lfw_10fold"]["accuracy_std"]:.2%}'
        print(line)
        del model
        torch.cuda.empty_cache()

    plot_roc(curves, os.path.join(a.out, 'roc.png'), f'ROC: {title}')
    with open(os.path.join(a.out, 'metrics.json'), 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['model', 'AUC', 'EER', 'TAR@FAR=1e-1', 'TAR@FAR=1e-2', 'TAR@FAR=1e-3',
                     'tau*', 'best_acc', 'lfw_acc_10fold', 'lfw_acc_std'])
        for name, m in results.items():
            t = m['tar_at_far']
            lf = m.get('lfw_10fold', {})
            wr.writerow([name, f'{m["auc"]:.4f}', f'{m["eer"]:.4f}', f'{t["0.1"]["tar"]:.4f}',
                         f'{t["0.01"]["tar"]:.4f}', f'{t["0.001"]["tar"]:.4f}',
                         f'{m["operating_point"]["tau_star"]:.4f}', f'{m["best_accuracy"]:.4f}',
                         f'{lf.get("accuracy_mean", float("nan")):.4f}', f'{lf.get("accuracy_std", float("nan")):.4f}'])
    print(f'\nРезультаты: {a.out}/metrics.json, summary.csv, roc.png, hist_*.png')


if __name__ == '__main__':
    main()
