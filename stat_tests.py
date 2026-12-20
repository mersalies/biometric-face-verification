"""
Статистическая проверка гипотез о качестве моделей (уровень значимости alpha = 0.05,
поправка Холма на множественные сравнения).

Гипотезы (H0 - «разницы нет», H1 - «разница есть»):
  H1  своя модель (эпоха 20) точнее первой версии v1;
  H2  FaceNet точнее своей модели;
  H3  ошибка предобработки влияет на качество (одни и те же веса, кропы legacy и fixed);
  H4  обучение до 20 эпох лучше, чем 5 эпох;
  H5  на снимках пользователя FaceNet пропускает «своих» чаще своей модели при равном номинальном FAR = 10%.

Методы для LFW (одни и те же 6000 пар у обеих моделей - выборки связанные):
  - точный тест Макнемара по решениям на каждой паре (порог по протоколу 10 фолдов);
  - парный t-тест и критерий Уилкоксона по точностям 10 фолдов;
  - бутстреп (2000 повторов) 95%-го интервала для разности AUC.
Для H5 - точный критерий Фишера (независимые выборки решений).

Результат: results/stat_tests.json, results/stat_tests.md; расстояния - results/distances/*.npy.
"""
import json
import os

import numpy as np
from scipy.stats import binomtest, fisher_exact, ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score

from evaluate_model import embed, load_model, read_lfw_pairs, sq_dist
from metrics import best_accuracy_threshold

ALPHA = 0.05
N_BOOT = 2000
SEED = 0
DIST_DIR = 'results/distances'

MODELS = {
    'v1': ('v1', 'models/v1_face_model.pth', 'legacy'),
    'own20': ('stronger', 'models/face_model_epoch_20.pth', 'legacy'),
    'own20_fixed': ('stronger', 'models/face_model_epoch_20.pth', 'fixed'),
    'own5': ('stronger', 'models/face_model_epoch_5.pth', 'legacy'),
    'facenet': ('facenet', 'models/facenet_vggface2.pth', 'fixed'),
}
TITLES = {'v1': 'v1', 'own20': 'своя, эпоха 20', 'own20_fixed': 'своя, эпоха 20 (fixed-кропы)',
          'own5': 'своя, эпоха 5', 'facenet': 'FaceNet'}
LFW_HYP = [
    ('H1', 'own20', 'v1', 'Своя модель (эпоха 20) точнее v1'),
    ('H2', 'facenet', 'own20', 'FaceNet точнее своей модели'),
    ('H3', 'own20', 'own20_fixed', 'Предобработка (legacy против fixed) влияет на качество одних и тех же весов'),
    ('H4', 'own20', 'own5', 'Обучение 20 эпох лучше, чем 5'),
]


def lfw_distances(name):
    """Расстояния на 6000 парах LFW (кэшируются на диск)."""
    os.makedirs(DIST_DIR, exist_ok=True)
    path = f'{DIST_DIR}/lfw_{name}.npy'
    arch, w, mode = MODELS[name]
    pa, pb, same, folds = read_lfw_pairs('data/raw/pairs.txt', f'data/processed/{mode}/lfw')
    if not os.path.exists(path):
        uniq = sorted(set(pa) | set(pb))
        idx = {p: i for i, p in enumerate(uniq)}
        emb = embed(load_model(w, arch), uniq)
        np.save(path, sq_dist(emb[[idx[p] for p in pa]], emb[[idx[p] for p in pb]]))
    return np.load(path), same, folds


def fold_decisions(d, same, folds):
    """Решение по каждой паре с порогом, подобранным на остальных 9 фолдах (протокол LFW)."""
    correct = np.zeros(len(d), bool)
    accs = []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        tau, _ = best_accuracy_threshold(d[tr], same[tr])
        correct[te] = (d[te] <= tau) == same[te]
        accs.append(correct[te].mean())
    return correct, np.array(accs)


def mcnemar_exact(ca, cb):
    b = int((ca & ~cb).sum())      # A прав, B ошибся
    c = int((~ca & cb).sum())      # A ошибся, B прав
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def bootstrap_auc_diff(da, db, same, rng):
    n = len(same)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = rng.integers(0, n, n)
        diffs[i] = roc_auc_score(same[s], -da[s]) - roc_auc_score(same[s], -db[s])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return float(lo), float(hi), float(max(p, 1 / N_BOOT))


def holm(pvals):
    """Поправка Холма — Бонферрони: возвращает скорректированные p-значения."""
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    rng = np.random.default_rng(SEED)
    dec = {}
    for name in MODELS:
        d, same, folds = lfw_distances(name)
        c, accs = fold_decisions(d, same, folds)
        dec[name] = (d, c, accs)
        print(f'{TITLES[name]:30s} точность LFW {accs.mean():.4f}')

    results = []
    for hid, a, b, text in LFW_HYP:
        da, ca, acc_a = dec[a]
        db, cb, acc_b = dec[b]
        bb, cc, p_mc = mcnemar_exact(ca, cb)
        t = ttest_rel(acc_a, acc_b)
        try:
            p_w = float(wilcoxon(acc_a, acc_b).pvalue)
        except ValueError:          # все разности нулевые
            p_w = 1.0
        lo, hi, p_boot = bootstrap_auc_diff(da, db, same, rng)
        results.append({
            'id': hid, 'hypothesis': text, 'A': TITLES[a], 'B': TITLES[b],
            'acc_A': float(acc_a.mean()), 'acc_B': float(acc_b.mean()),
            'acc_diff': float(acc_a.mean() - acc_b.mean()),
            'mcnemar_A_right_B_wrong': bb, 'mcnemar_A_wrong_B_right': cc, 'p_mcnemar': p_mc,
            't_stat': float(t.statistic), 'p_ttest': float(t.pvalue), 'p_wilcoxon': p_w,
            'auc_A': float(roc_auc_score(same, -da)), 'auc_B': float(roc_auc_score(same, -db)),
            'auc_diff_ci95': [lo, hi], 'p_bootstrap_auc': p_boot,
            'primary_test': 'Макнемар',
        })

    # H5: пользователь, «вы, другие дни», при номинальном FAR = 10% на LFW
    uf = json.load(open('results/user_facenet.json'))['groups']['вы, другие дни']
    uo = json.load(open('results/user_stronger.json'))['groups']['вы, другие дни']
    kf, ko = round(uf['accept@FAR 10%'] * uf['n']), round(uo['accept@FAR 10%'] * uo['n'])
    table = [[kf, uf['n'] - kf], [ko, uo['n'] - ko]]
    _, p_f = fisher_exact(table)
    results.append({
        'id': 'H5', 'hypothesis': 'На снимках пользователя FaceNet пропускает «своих» чаще своей модели (FAR = 10%)',
        'A': 'FaceNet', 'B': 'своя, эпоха 20',
        'accepted_A': f'{kf}/{uf["n"]}', 'accepted_B': f'{ko}/{uo["n"]}',
        'p_fisher': float(p_f), 'primary_test': 'Фишер',
    })

    prim = np.array([r['p_mcnemar'] if r['primary_test'] == 'Макнемар' else r['p_fisher'] for r in results])
    for r, pa in zip(results, holm(prim)):
        r['p_primary_holm'] = float(pa)
        r['reject_H0'] = bool(pa < ALPHA)

    os.makedirs('results', exist_ok=True)
    with open('results/stat_tests.json', 'w') as f:
        json.dump({'alpha': ALPHA, 'n_bootstrap': N_BOOT, 'seed': SEED, 'tests': results}, f,
                  ensure_ascii=False, indent=1)

    fmt = lambda p: '< 0.0001' if p < 1e-4 else f'{p:.4f}'
    L = ['| Гипотеза | A | B | Точность A / B, % | Макнемар: b / c | p (Макнемар) | p (t-тест, 10 фолдов) | '
         'p (Уилкоксон) | ΔAUC, 95% ДИ (бутстреп) | p с поправкой Холма | Вывод (α = 0,05) |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        verdict = 'H0 отвергается' if r['reject_H0'] else 'H0 не отвергается'
        if r['id'] == 'H5':
            L.append(f'| {r["id"]}. {r["hypothesis"]} | {r["A"]} | {r["B"]} | {r["accepted_A"]} / {r["accepted_B"]} пропущено | — | '
                     f'{fmt(r["p_fisher"])} (Фишер) | — | — | — | {fmt(r["p_primary_holm"])} | {verdict} |')
        else:
            lo, hi = r['auc_diff_ci95']
            L.append(f'| {r["id"]}. {r["hypothesis"]} | {r["A"]} | {r["B"]} | {100 * r["acc_A"]:.2f} / {100 * r["acc_B"]:.2f} | '
                     f'{r["mcnemar_A_right_B_wrong"]} / {r["mcnemar_A_wrong_B_right"]} | {fmt(r["p_mcnemar"])} | '
                     f'{fmt(r["p_ttest"])} | {fmt(r["p_wilcoxon"])} | [{lo:+.4f}; {hi:+.4f}] | '
                     f'{fmt(r["p_primary_holm"])} | {verdict} |')
    with open('results/stat_tests.md', 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
