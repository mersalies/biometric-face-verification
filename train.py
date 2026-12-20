"""
Обучение модели эмбеддинга лиц на GPU (Triplet Loss, отбор batch hard).

Что делается:
  - данные делятся на обучение и валидацию 80/20 ПО ЛЮДЯМ (в валидации нет обучающих лиц);
  - батч = P человек x K снимков, для каждого якоря берётся самый далёкий positive
    и самый близкий negative (batch hard), отступ alpha = 0.2;
  - расстояние - квадрат евклидовой нормы разности нормированных эмбеддингов;
  - аугментация: случайное отражение по горизонтали, яркость и контраст;
  - после каждой эпохи на валидации считаются AUC, EER, TAR@FAR; лучшая эпоха
    выбирается по EER валидации (LFW в выборе не участвует, это тест).

Вход: папки после preprocess.py --mode fixed (person/img.png).

Пример:
  python train.py --data data/processed/fixed/train_vgg data/processed/fixed/train_digi \
      --arch resnet34 --epochs 30 --out runs/resnet34
Продолжить прерванное обучение: тот же вызов с --resume.
"""
import argparse
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from tqdm import tqdm

from evaluate_model import all_pairs_distances
from loss import BatchHardTripletLoss
from metrics import verification_metrics
from model import ARCHS

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOG_PATH = None


def log(msg):
    """Печать в терминал и дозапись в <out>/train.log."""
    print(msg, flush=True)
    if LOG_PATH:
        with open(LOG_PATH, 'a') as f:
            f.write(msg + '\n')
NORMALIZE = transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)

train_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    NORMALIZE,
])
eval_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    NORMALIZE,
])


# ---------------- данные ----------------

def scan_people(dirs):
    """{'набор/человек': [пути]} по всем папкам; префикс набора исключает совпадение имён."""
    people = {}
    for root in dirs:
        tag = os.path.basename(root.rstrip('/'))
        for person in sorted(os.listdir(root)):
            pdir = os.path.join(root, person)
            if not os.path.isdir(pdir):
                continue
            imgs = sorted(os.path.join(pdir, f) for f in os.listdir(pdir) if f.endswith('.png'))
            if len(imgs) >= 2:                      # для тройки нужно минимум 2 снимка человека
                people[f'{tag}/{person}'] = imgs
    return people


def split_people(people, val_frac, seed, split_path):
    if os.path.exists(split_path):
        with open(split_path) as f:
            s = json.load(f)
        log(f'Разбиение загружено из {split_path}')
        return s['train'], s['val']
    ids = sorted(people)
    random.Random(seed).shuffle(ids)
    n_val = int(len(ids) * val_frac)
    val, train = sorted(ids[:n_val]), sorted(ids[n_val:])
    with open(split_path, 'w') as f:
        json.dump({'seed': seed, 'val_frac': val_frac, 'train': train, 'val': val}, f, indent=1)
    return train, val


class FaceDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items                          # список (путь, метка)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert('RGB')), label


class PKBatchSampler(Sampler):
    """Батчи из P случайных людей по K снимков. Число батчей за эпоху = снимков / (P*K)."""

    def __init__(self, labels, P, K, seed=0):
        self.by_label = {}
        for idx, y in enumerate(labels):
            self.by_label.setdefault(y, []).append(idx)
        self.labels = list(self.by_label)
        self.P, self.K = P, K
        self.n_batches = len(labels) // (P * K)
        self.rng = random.Random(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        order = []
        for _ in range(self.n_batches):
            if len(order) < self.P:
                fresh = self.labels[:]
                self.rng.shuffle(fresh)
                order += fresh
            persons, order = order[:self.P], order[self.P:]
            batch = []
            for y in persons:
                idxs = self.by_label[y]
                pick = self.rng.sample(idxs, self.K) if len(idxs) >= self.K else self.rng.choices(idxs, k=self.K)
                batch += pick
            yield batch


# ---------------- валидация ----------------

@torch.no_grad()
def validate(model, val_items, batch_size, eps):
    model.eval()
    loader = DataLoader(FaceDataset(val_items, eval_transform), batch_size=batch_size,
                        num_workers=6, pin_memory=True)
    embs = []
    for x, _ in loader:
        with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
            embs.append(model(x.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)).float().cpu())
    emb = torch.nn.functional.normalize(torch.cat(embs), dim=1)
    labels = np.array([y for _, y in val_items])
    dist, same = all_pairs_distances(emb, labels)
    m, _ = verification_metrics(dist, same, eps=eps)
    return m


# ---------------- обучение ----------------

def plot_history(hist, out_dir):
    ep = [h['epoch'] for h in hist]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [h['train_loss'] for h in hist], marker='o')
    ax[0].set(title='Функция потерь (batch hard)', xlabel='эпоха')
    ax[1].plot(ep, [h['val_eer'] * 100 for h in hist], marker='o', color='C1')
    ax[1].set(title='EER на валидации, %', xlabel='эпоха')
    ax[2].plot(ep, [h['d_pos'] for h in hist], marker='o', label='d(a, p) трудный')
    ax[2].plot(ep, [h['d_neg'] for h in hist], marker='o', label='d(a, n) трудный')
    ax[2].set(title='Расстояния в батче', xlabel='эпоха')
    ax[2].legend()
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'training_curves.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', nargs='+', required=True, help='папки person/img.png')
    ap.add_argument('--arch', choices=sorted(ARCHS), default='resnet34')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--P', type=int, default=32, help='людей в батче')
    ap.add_argument('--K', type=int, default=4, help='снимков на человека в батче')
    ap.add_argument('--margin', type=float, default=0.2)
    ap.add_argument('--soft-margin', action='store_true', help='мягкий отступ softplus вместо max(0, . + alpha)')
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--warmup-epochs', type=float, default=1.0)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--val-per-person', type=int, default=8, help='снимков на человека в валидации')
    ap.add_argument('--eps', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=8, help='ранняя остановка, эпох без улучшения EER')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-steps', type=int, default=0, help='ограничить шаги за эпоху (для проверки)')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    global LOG_PATH
    LOG_PATH = os.path.join(a.out, 'train.log')
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    log(f'Устройство: {DEVICE}' + (f' ({torch.cuda.get_device_name(0)})' if DEVICE.type == 'cuda' else ''))

    people = scan_people(a.data)
    train_ids, val_ids = split_people(people, a.val_frac, a.seed, os.path.join(a.out, 'split.json'))
    label_of = {p: i for i, p in enumerate(train_ids)}
    train_items = [(img, label_of[p]) for p in train_ids for img in people[p]]
    rng = random.Random(a.seed)
    val_items = [(img, j) for j, p in enumerate(val_ids)
                 for img in rng.sample(people[p], min(a.val_per_person, len(people[p])))]
    log(f'Обучение: {len(train_ids)} человек, {len(train_items)} снимков | '
          f'валидация: {len(val_ids)} человек, {len(val_items)} снимков')

    sampler = PKBatchSampler([y for _, y in train_items], a.P, a.K, seed=a.seed)
    loader = DataLoader(FaceDataset(train_items, train_transform), batch_sampler=sampler,
                        num_workers=a.workers, pin_memory=True, persistent_workers=True)
    steps_per_epoch = min(len(sampler), a.max_steps) if a.max_steps else len(sampler)

    model = ARCHS[a.arch](embedding_size=128).to(DEVICE).to(memory_format=torch.channels_last)
    criterion = BatchHardTripletLoss(margin=a.margin, soft=a.soft_margin)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total_steps = a.epochs * steps_per_epoch
    warmup = int(a.warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / max(warmup, 1) if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))))
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == 'cuda')

    ckpt_path = os.path.join(a.out, 'checkpoint.pt')
    hist, start_epoch, best_eer, bad_epochs = [], 1, float('inf'), 0
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler'])
        hist, best_eer, bad_epochs = ck['hist'], ck['best_eer'], ck['bad_epochs']
        start_epoch = ck['epoch'] + 1
        log(f'Продолжаю с эпохи {start_epoch}, лучший EER валидации {best_eer:.2%}')

    with open(os.path.join(a.out, 'config.json'), 'w') as f:
        json.dump(vars(a) | {'n_train_people': len(train_ids), 'n_train_images': len(train_items),
                             'n_val_people': len(val_ids), 'n_val_images': len(val_items),
                             'steps_per_epoch': steps_per_epoch, 'torch': torch.__version__}, f, indent=1)

    for epoch in range(start_epoch, a.epochs + 1):
        model.train()
        t0 = time.time()
        s_loss = s_active = s_pos = s_neg = 0.0
        pbar = tqdm(loader, total=steps_per_epoch, desc=f'Эпоха {epoch}/{a.epochs}')
        for step, (x, y) in enumerate(pbar):
            if step >= steps_per_epoch:
                break
            x = x.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(DEVICE, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
                emb = model(x)
            loss, st = criterion(emb, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sched.step()
            s_loss += loss.item(); s_active += st['active']; s_pos += st['d_pos']; s_neg += st['d_neg']
            pbar.set_postfix(loss=f'{loss.item():.3f}', active=f'{st["active"]:.2f}',
                             lr=f'{sched.get_last_lr()[0]:.1e}')
        n = step + 1 if step < steps_per_epoch else steps_per_epoch
        train_time = time.time() - t0

        vm = validate(model, val_items, a.P * a.K, a.eps)
        h = {'epoch': epoch, 'train_loss': s_loss / n, 'active': s_active / n,
             'd_pos': s_pos / n, 'd_neg': s_neg / n, 'lr': sched.get_last_lr()[0],
             'val_auc': vm['auc'], 'val_eer': vm['eer'],
             'val_tar_at_far_1e-2': vm['tar_at_far']['0.01']['tar'],
             'val_tar_at_far_1e-3': vm['tar_at_far']['0.001']['tar'],
             'train_seconds': round(train_time, 1)}
        hist.append(h)
        improved = vm['eer'] < best_eer
        log(f'[{epoch}] loss {h["train_loss"]:.4f} | активных троек {h["active"]:.0%} | '
              f'd+ {h["d_pos"]:.3f} d- {h["d_neg"]:.3f} | val AUC {vm["auc"]:.4f} EER {vm["eer"]:.2%} '
              f'TAR@FAR=1e-2 {h["val_tar_at_far_1e-2"]:.2%} | {train_time / 60:.1f} мин'
              + ('  * лучшая' if improved else ''))
        if h['d_neg'] < 0.05 and h['d_pos'] < 0.05:
            log('ВНИМАНИЕ: все расстояния около нуля - похоже на схлопывание f(x) = const. '
                  'Уменьшите --lr или увеличьте --K.')

        torch.save(model.state_dict(), os.path.join(a.out, 'last.pth'))
        if improved:
            best_eer, bad_epochs = vm['eer'], 0
            torch.save(model.state_dict(), os.path.join(a.out, 'best.pth'))
        else:
            bad_epochs += 1
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                    'hist': hist, 'best_eer': best_eer, 'bad_epochs': bad_epochs}, ckpt_path)
        with open(os.path.join(a.out, 'history.json'), 'w') as f:
            json.dump(hist, f, indent=1)
        plot_history(hist, a.out)
        if bad_epochs >= a.patience:
            log(f'Ранняя остановка: {a.patience} эпох без улучшения EER валидации')
            break

    log(f'Готово. Лучший EER валидации {best_eer:.2%}. Веса: {a.out}/best.pth, {a.out}/last.pth')


if __name__ == '__main__':
    main()
