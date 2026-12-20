"""
Съёмка снимков пользователя с веб-камеры для базы (папка live/ или любая другая).
Сохраняются только кадры, на которых MTCNN нашла лицо; первые кадры пропускаются,
пока камера подстраивает экспозицию.

Пример:
  python capture_user.py --n 10 --out "~/VS Code/Project Python/face project/data/live"
"""
import argparse
import os
import time
from datetime import datetime

import cv2
from PIL import Image

from preprocess import make_mtcnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prefix', default='live')
    ap.add_argument('--interval', type=float, default=1.5, help='секунд между снимками')
    ap.add_argument('--delay', type=float, default=5, help='пауза перед началом')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--min-prob', type=float, default=0.95)
    a = ap.parse_args()

    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    mtcnn = make_mtcnn()
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit('Камера не открылась')
    for _ in range(30):                          # прогрев: автоэкспозиция и баланс белого
        cap.read()
    print(f'Старт через {a.delay:.0f} с...', flush=True)
    time.sleep(a.delay)

    saved, tries = [], 0
    while len(saved) < a.n and tries < a.n * 4:
        tries += 1
        for _ in range(3):                       # сбросить кадры из буфера
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            continue
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes, probs = mtcnn.detect(img)
        if boxes is None or max(probs) < a.min_prob:
            print(f'  кадр {tries}: лицо не найдено, повтор', flush=True)
            time.sleep(0.5)
            continue
        ts = datetime.now().strftime('%Y%m%dT%H%M%S')
        path = os.path.join(out, f'{a.prefix}_{ts}_{len(saved) + 1:03d}.jpg')
        cv2.imwrite(path, frame)
        saved.append(path)
        print(f'  снимок {len(saved)}/{a.n}: {os.path.basename(path)} (p = {max(probs):.3f})', flush=True)
        time.sleep(a.interval)
    cap.release()
    print(f'Сохранено {len(saved)} снимков в {out}')


if __name__ == '__main__':
    main()
