"""
Общие графики: ROC и распределения расстояний трёх моделей на LFW.
Результат: results/figures/roc_lfw_compare.png, hist_lfw_compare.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate_model import embed, load_model, read_lfw_pairs, sq_dist
from metrics import verification_metrics

MODELS = [
    ('v1 (неглубокая, своя)', 'v1', 'models/v1_face_model.pth', 'legacy'),
    ('ResNet-блоки, эпоха 20 (своя)', 'stronger', 'models/face_model_epoch_20.pth', 'legacy'),
    ('FaceNet (предобученная, VGGFace2)', 'facenet', 'models/facenet_vggface2.pth', 'fixed'),
]
OUT = 'results/figures'


def main():
    os.makedirs(OUT, exist_ok=True)
    curves = []
    for title, arch, w, mode in MODELS:
        pa, pb, same, _ = read_lfw_pairs('data/raw/pairs.txt', f'data/processed/{mode}/lfw')
        uniq = sorted(set(pa) | set(pb))
        idx = {p: i for i, p in enumerate(uniq)}
        emb = embed(load_model(w, arch), uniq)
        d = sq_dist(emb[[idx[p] for p in pa]], emb[[idx[p] for p in pb]])
        m, (far, tar, _) = verification_metrics(d, same)
        curves.append((title, far, tar, m, d, same))
        print(f'{title}: AUC {m["auc"]:.4f}, EER {m["eer"]:.2%}')

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for title, far, tar, m, _, _ in curves:
        ax[0].plot(far, tar, label=f'{title}: AUC = {m["auc"]:.3f}')
        ax[1].semilogx(np.clip(far, 1 / 3000, 1), tar, label=f'{title}: EER = {m["eer"]:.1%}')
    ax[0].plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax[0].set(xlabel='FAR', ylabel='TAR = 1 − FRR', title='ROC на LFW (6000 пар)')
    ax[1].set(xlabel='FAR (лог. шкала)', ylabel='TAR', title='Область малых FAR')
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/roc_lfw_compare.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    bins = np.linspace(0, 4, 81)
    for a, (title, _, _, m, d, same) in zip(ax, curves):
        a.hist(d[same], bins=bins, density=True, alpha=0.6, label='«свои»')
        a.hist(d[~same], bins=bins, density=True, alpha=0.6, label='«чужие»')
        a.axvline(m['eer_threshold'], color='k', ls='--', lw=1, label='порог EER')
        a.set(title=title, xlabel='d = ‖f(x₁) − f(x₂)‖²')
        a.grid(True, alpha=0.3)
        a.legend(fontsize=8)
    ax[0].set_ylabel('плотность')
    fig.tight_layout()
    fig.savefig(f'{OUT}/hist_lfw_compare.png', dpi=200)
    plt.close(fig)
    print(f'Графики: {OUT}/')


if __name__ == '__main__':
    main()
