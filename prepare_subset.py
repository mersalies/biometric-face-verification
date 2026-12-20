"""
Извлекает подвыборку людей из zip-архива набора (VGGFace2, DigiFace-1M)
в папку out_dir/person/img без распаковки всего архива.

Пример:
  python prepare_subset.py "~/VS Code/Project Python/datasets/train.zip" data/raw/vggface2_sub \
      --persons 100 --per-person 20 --seed 0
"""
import argparse
import os
import random
import zipfile
from collections import defaultdict

IMG_EXT = ('.jpg', '.jpeg', '.png')


def extract_subset(zip_path, out_dir, persons, per_person, seed=0, skip_first=0):
    zip_path = os.path.expanduser(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        by_person = defaultdict(list)
        for name in z.namelist():
            parts = name.split('/')
            if len(parts) == 2 and parts[1].lower().endswith(IMG_EXT):
                by_person[parts[0]].append(name)
        ids = sorted(p for p, v in by_person.items() if len(v) >= 2)
        rng = random.Random(seed)
        rng.shuffle(ids)
        chosen = sorted(ids[skip_first:skip_first + persons])
        n = 0
        for p in chosen:
            files = sorted(by_person[p])
            rng.shuffle(files)
            for name in files[:per_person]:
                dst = os.path.join(out_dir, name)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with z.open(name) as src, open(dst, 'wb') as f:
                        f.write(src.read())
                n += 1
    print(f'{zip_path}: {len(chosen)} человек, {n} изображений -> {out_dir}')
    return chosen


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('zip_path')
    ap.add_argument('out_dir')
    ap.add_argument('--persons', type=int, default=100)
    ap.add_argument('--per-person', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    extract_subset(a.zip_path, a.out_dir, a.persons, a.per_person, a.seed)
