"""
Программа биометрической верификации по лицу.

Регистрация (шаблон из папки с фотографиями или с камеры):
  python main.py enroll alex --photos photos/alex
  python main.py enroll alex --camera 10

Проверка (снимок из файла или с камеры):
  python main.py verify alex --image test.jpg
  python main.py verify alex --camera
"""
import argparse
import os
import sys
import time

import torch
from PIL import Image

from setting import MIN_MATCHES, TEMPLATE_DIR, THRESHOLD


def enroll(user, photos=None, camera_shots=0):
    from obrabotka_face import generation_embedding, get_face_embedding
    out_dir = os.path.join(TEMPLATE_DIR, user)
    if photos:
        n = generation_embedding(photos, out_dir)
    else:
        from camera import take_photo
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        for i in range(camera_shots):
            img = take_photo()
            emb = get_face_embedding(img) if img is not None else None
            if emb is None:
                print(f'Снимок {i + 1}: лицо не найдено')
            else:
                torch.save(emb, os.path.join(out_dir, f'cam_{int(time.time() * 1000)}.pt'))
                n += 1
                print(f'Снимок {i + 1}: сохранён')
            time.sleep(0.5)
    print(f'Пользователь «{user}»: в шаблоне {len(os.listdir(out_dir))} эмбеддингов')
    return n


def verify_user(user, image=None, camera=False, threshold=THRESHOLD, min_matches=MIN_MATCHES):
    from obrabotka_face import get_face_embedding
    from verifecations import load_template, verify
    tdir = os.path.join(TEMPLATE_DIR, user)
    if not os.path.isdir(tdir):
        sys.exit(f'Нет шаблона {tdir}: сначала выполните enroll')
    if camera:
        from camera import take_photo
        img = take_photo()
        if img is None:
            sys.exit('Не удалось получить снимок с камеры')
    else:
        img = Image.open(image)
    emb = get_face_embedding(img)
    if emb is None:
        print('Лицо не найдено (FTA). Повторите попытку.')
        return None
    r = verify(emb, load_template(tdir), threshold, min_matches)
    verdict = 'ДОСТУП РАЗРЕШЁН' if r['accepted'] else 'ДОСТУП ЗАПРЕЩЁН'
    print(f'{verdict}: совпало {r["matches"]} из {r["n_template"]} (нужно {r["required"]}), '
          f'мин. расстояние {r["min_distance"]:.3f}, порог {r["threshold"]:.3f}')
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('enroll', help='регистрация пользователя')
    e.add_argument('user')
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument('--photos', help='папка с фотографиями пользователя')
    g.add_argument('--camera', type=int, metavar='N', help='сделать N снимков с камеры')
    v = sub.add_parser('verify', help='проверка пользователя')
    v.add_argument('user')
    g = v.add_mutually_exclusive_group(required=True)
    g.add_argument('--image', help='файл со снимком')
    g.add_argument('--camera', action='store_true', help='снимок с камеры')
    v.add_argument('--threshold', type=float, default=THRESHOLD)
    v.add_argument('--min-matches', type=int, default=MIN_MATCHES)
    a = ap.parse_args()

    if a.cmd == 'enroll':
        enroll(a.user, photos=a.photos, camera_shots=a.camera or 0)
    else:
        verify_user(a.user, image=a.image, camera=a.camera, threshold=a.threshold, min_matches=a.min_matches)


if __name__ == '__main__':
    main()
