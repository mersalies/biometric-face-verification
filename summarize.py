"""Сводит results/*/metrics.json в одну таблицу results/summary_all.csv."""
import csv
import glob
import json
import os

rows = []
for path in sorted(glob.glob('results/*/metrics.json')):
    exp = os.path.basename(os.path.dirname(path))
    for model, m in json.load(open(path)).items():
        t = m['tar_at_far']
        lf = m.get('lfw_10fold')
        rows.append({
            'эксперимент': exp,
            'модель': model,
            'пар своих': m['n_genuine'],
            'пар чужих': m['n_impostor'],
            'AUC': f'{m["auc"]:.4f}',
            'EER, %': f'{100 * m["eer"]:.2f}',
            'TAR@FAR=10%, %': f'{100 * t["0.1"]["tar"]:.1f}',
            'TAR@FAR=1%, %': f'{100 * t["0.01"]["tar"]:.1f}',
            'TAR@FAR=0.1%, %': f'{100 * t["0.001"]["tar"]:.1f}',
            'порог EER': f'{m["eer_threshold"]:.3f}',
            'LFW точность, %': f'{100 * lf["accuracy_mean"]:.2f} ± {100 * lf["accuracy_std"]:.2f}' if lf else '',
            'ср. d своих': f'{m["mean_dist_genuine"]:.3f}',
            'ср. d чужих': f'{m["mean_dist_impostor"]:.3f}',
        })

with open('results/summary_all.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
    w.writeheader()
    w.writerows(rows)
print(f'{len(rows)} строк -> results/summary_all.csv')
