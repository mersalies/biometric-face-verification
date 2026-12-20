"""
Метрики верификации по ГОСТ Р ИСО/МЭК 19795-1.

Вход: расстояния d (меньше = похожее) и метки is_same (1 - «свой», 0 - «чужой»).
Решение «допустить» принимается при d <= tau.

  FAR(tau) = доля «чужих» с d <= tau,  FRR(tau) = доля «своих» с d > tau,
  TAR = 1 - FRR, EER: FAR = FRR, TAR@FAR = max TAR при FAR <= заданного,
  tau* = argmax TAR(tau) при FAR(tau) <= eps  (формула выбора рабочего порога).
"""
import numpy as np
from sklearn.metrics import roc_curve, auc

FAR_TARGETS = (1e-1, 1e-2, 1e-3)


def roc_from_distances(dist, is_same):
    """ROC в терминах расстояний. Возвращает far, tar, tau (tau по возрастанию)."""
    dist = np.asarray(dist, dtype=np.float64)
    is_same = np.asarray(is_same, dtype=bool)
    far, tar, thr = roc_curve(is_same, -dist, drop_intermediate=False)
    tau = -thr                      # первый порог sklearn = +inf -> tau = -inf (никого не пускаем)
    return far, tar, tau


def eer(far, tar, tau):
    frr = 1.0 - tar
    i = int(np.argmin(np.abs(frr - far)))
    return float((far[i] + frr[i]) / 2), float(tau[i])


def tar_at_far(far, tar, tau, target):
    """Максимальный TAR при FAR <= target и соответствующий порог."""
    ok = np.where(far <= target + 1e-12)[0]
    j = ok[np.argmax(tar[ok])]
    return float(tar[j]), float(tau[j]), float(far[j])


def best_accuracy_threshold(dist, is_same):
    """Порог, максимизирующий точность (для протокола LFW; для СКУД не рабочий)."""
    dist = np.asarray(dist)
    is_same = np.asarray(is_same, dtype=bool)
    order = np.argsort(dist)
    d, y = dist[order], is_same[order]
    # при tau = d[k] допускаются первые k+1 пар
    tp = np.cumsum(y)
    tn = (~y).sum() - np.cumsum(~y)
    acc = (tp + tn) / len(y)
    k = int(np.argmax(acc))
    tau = d[k] if k + 1 >= len(d) else (d[k] + d[k + 1]) / 2
    return float(tau), float(acc[k])


def accuracy_at(dist, is_same, tau):
    return float(np.mean((np.asarray(dist) <= tau) == np.asarray(is_same, dtype=bool)))


def verification_metrics(dist, is_same, far_targets=FAR_TARGETS, eps=1e-3):
    dist = np.asarray(dist, dtype=np.float64)
    is_same = np.asarray(is_same, dtype=bool)
    far, tar, tau = roc_from_distances(dist, is_same)
    eer_val, eer_tau = eer(far, tar, tau)
    acc_tau, acc = best_accuracy_threshold(dist, is_same)
    tar_star, tau_star, far_star = tar_at_far(far, tar, tau, eps)
    pos, neg = dist[is_same], dist[~is_same]
    return {
        'n_genuine': int(is_same.sum()),
        'n_impostor': int((~is_same).sum()),
        'mean_dist_genuine': float(pos.mean()),
        'mean_dist_impostor': float(neg.mean()),
        'std_dist_genuine': float(pos.std()),
        'std_dist_impostor': float(neg.std()),
        'auc': float(auc(far, tar)),
        'eer': eer_val,
        'eer_threshold': eer_tau,
        'tar_at_far': {f'{t:g}': {'tar': v, 'threshold': th, 'far_actual': fa}
                       for t in far_targets for v, th, fa in [tar_at_far(far, tar, tau, t)]},
        'operating_point': {'eps': eps, 'tau_star': tau_star, 'tar': tar_star,
                            'frr': 1 - tar_star, 'far': far_star},
        'best_accuracy': acc,
        'best_accuracy_threshold': acc_tau,
        # минимально различимый FAR: 1 / число «чужих» пар
        'far_resolution': 1.0 / max(int((~is_same).sum()), 1),
    }, (far, tar, tau)


def lfw_10fold(dist, is_same, folds):
    """Стандартный протокол LFW: порог подбирается на 9 фолдах, проверяется на 10-м."""
    dist = np.asarray(dist)
    is_same = np.asarray(is_same, dtype=bool)
    folds = np.asarray(folds)
    accs, taus = [], []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        tau, _ = best_accuracy_threshold(dist[tr], is_same[tr])
        accs.append(accuracy_at(dist[te], is_same[te], tau))
        taus.append(tau)
    return {'accuracy_mean': float(np.mean(accs)), 'accuracy_std': float(np.std(accs)),
            'fold_accuracies': [float(a) for a in accs], 'fold_thresholds': [float(t) for t in taus]}
