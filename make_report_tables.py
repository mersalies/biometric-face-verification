"""
Собирает итоговые таблицы из results/*.json в один Markdown-файл (по умолчанию ИТОГИ.md).
Все числа берутся из сохранённых результатов, ничего не вводится вручную.
"""
import argparse
import json
from datetime import date

LFW = [
    ('v1, неглубокая (своя)', 'results/lfw_v1_legacy/metrics.json', 'v1_face_model'),
    ('ResNet-блоки, эпоха 5 (своя)', 'results/lfw_legacy/metrics.json', 'face_model_epoch_5'),
    ('ResNet-блоки, эпоха 10 (своя)', 'results/lfw_legacy/metrics.json', 'face_model_epoch_10'),
    ('ResNet-блоки, эпоха 15 (своя)', 'results/lfw_legacy/metrics.json', 'face_model_epoch_15'),
    ('ResNet-блоки, эпоха 20 (своя)', 'results/lfw_legacy/metrics.json', 'face_model_epoch_20'),
    ('FaceNet, VGGFace2 (предобученная)', 'results/lfw_facenet_fixed/metrics.json', 'facenet_vggface2'),
]
PREPROC = [
    ('v1', 'results/lfw_v1_legacy/metrics.json', 'results/lfw_v1_fixed/metrics.json', 'v1_face_model'),
    ('эпоха 20', 'results/lfw_legacy/metrics.json', 'results/lfw_fixed/metrics.json', 'face_model_epoch_20'),
]
USER = [('v1', 'results/user_v1.json'), ('Своя, эпоха 20', 'results/user_stronger.json'),
        ('FaceNet', 'results/user_facenet.json')]


def pct(x, nd=1):
    return f'{100 * x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='ИТОГИ.md')
    a = ap.parse_args()
    L = []
    L.append(f'# Итоги экспериментов\n\nСформировано `make_report_tables.py` {date.today():%d.%m.%Y} '
             'из файлов `results/`. Все числа получены запуском кода.\n')

    L.append('## 1. Верификация на LFW (6000 пар, 10 фолдов)\n')
    L.append('| Модель | Точность LFW, % | AUC | EER, % | TAR@FAR=10%, % | TAR@FAR=1%, % | TAR@FAR=0,1%, % | Порог τ* (FAR ≤ 0,1%) |')
    L.append('|---|---|---|---|---|---|---|---|')
    for name, path, key in LFW:
        m = json.load(open(path))[key]
        t, lf = m['tar_at_far'], m['lfw_10fold']
        L.append(f'| {name} | {pct(lf["accuracy_mean"], 2)} ± {pct(lf["accuracy_std"], 2)} | {m["auc"]:.4f} | '
                 f'{pct(m["eer"], 2)} | {pct(t["0.1"]["tar"])} | {pct(t["0.01"]["tar"])} | '
                 f'{pct(t["0.001"]["tar"])} | {m["operating_point"]["tau_star"]:.3f} |')
    L.append('\nTAR при FAR = 0,1% на LFW опирается всего на 3000 пар «чужих» (≈ 3 ложных допуска), '
             'поэтому это значение грубое.\n')

    L.append('## 2. Влияние ошибки предобработки (собственные модели)\n')
    L.append('Веса обучены на кропах, испорченных `to_pil_image` (режим `legacy`). Оценка на корректных кропах (`fixed`):\n')
    L.append('| Модель | Точность LFW, legacy | Точность LFW, fixed | EER, legacy | EER, fixed |')
    L.append('|---|---|---|---|---|')
    for name, pl, pf, key in PREPROC:
        ml, mf = json.load(open(pl))[key], json.load(open(pf))[key]
        L.append(f'| {name} | {pct(ml["lfw_10fold"]["accuracy_mean"], 2)} | {pct(mf["lfw_10fold"]["accuracy_mean"], 2)} | '
                 f'{pct(ml["eer"], 2)} | {pct(mf["eer"], 2)} |')
    L.append('')

    L.append('## 3. Проверка на пользователе (веб-камера)\n')
    u0 = json.load(open(USER[0][1]))
    L.append(f'Шаблон: {u0["n_template"]} снимков одной сессии (27.08.2026), правило «3 из {u0["n_template"]}». '
             'В квадратных скобках — точный 95%-й доверительный интервал (Клоппер — Пирсон).\n')
    groups = list(u0['groups'])
    for name, path in USER:
        u = json.load(open(path))
        L.append(f'### {name} ({u["mode"]})\n')
        L.append('| Группа | n | ' + ' | '.join(f'Пропущено при {k} (τ = {v:.3f})' for k, v in u['thresholds'].items()) + ' |')
        L.append('|---|---|' + '---|' * len(u['thresholds']))
        for g in groups:
            r = u['groups'][g]
            cells = []
            for k in u['thresholds']:
                lo, hi = r[f'accept_ci95@{k}']
                cells.append(f'{pct(r[f"accept@{k}"], 0)}% [{pct(lo, 0)}; {pct(hi, 0)}]')
            L.append(f'| {g} | {r["n"]} | ' + ' | '.join(cells) + ' |')
        L.append('')
    L.append('Ожидаемые доли: для «вы» — как можно выше (TAR), для «чужие» и «фото на телефоне» — как можно ниже. '
             'Фото на экране FaceNet узнаёт как вас: защита от атак предъявления требует отдельной проверки живости.\n')

    try:
        st = json.load(open('results/stat_tests.json'))
        table = open('results/stat_tests.md').read()
    except FileNotFoundError:
        st = None
    if st:
        L.append('## 4. Статистическая проверка гипотез\n')
        L.append(f'Уровень значимости α = {st["alpha"]}. Основной тест для LFW — точный тест Макнемара по решениям '
                 'на тех же 6000 парах (выборки связанные; порог каждой пары подобран на остальных 9 фолдах). '
                 'Для проверки устойчивости вывода добавлены парный t-тест и критерий Уилкоксона по точностям 10 фолдов, '
                 f'а также бутстреп-интервал разности AUC ({st["n_bootstrap"]} повторов). Для H5 используется точный '
                 'критерий Фишера. p-значения основных тестов скорректированы по Холму на 5 сравнений. '
                 'Тесты двусторонние, направление эффекта определяется знаком разности. '
                 'b и c — число пар, где верно решила только модель A или только B.\n')
        L.append(table)
        h3 = next(t for t in st['tests'] if t['id'] == 'H3')
        L.append(f'**Замечание к H3.** Эффект небольшой: {100 * h3["acc_diff"]:.2f} п.п. точности. Тест Макнемара '
                 f'(p = {h3["p_mcnemar"]:.4f}) и бутстреп-интервал ΔAUC подтверждают его, а тесты по 10 фолдам — нет '
                 f'(t-тест p = {h3["p_ttest"]:.3f}, Уилкоксон p = {h3["p_wilcoxon"]:.3f}): при n = 10 их мощность мала. '
                 'Вывод о влиянии предобработки статистически значим, но эффект слабый. Минимально возможное '
                 'p критерия Уилкоксона при n = 10 равно 0,002, поэтому в H1, H2 он не может показать меньшее значение.\n')

    with open(a.out, 'w') as f:
        f.write('\n'.join(L))
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
