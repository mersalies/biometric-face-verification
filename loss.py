# triplet/loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class TripletLoss(nn.Module):
    def __init__(self, margin=0.5):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        distance_positive = F.pairwise_distance(anchor, positive, p=2)
        distance_negative = F.pairwise_distance(anchor, negative, p=2)

        losses = F.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()


class BatchHardTripletLoss(nn.Module):
    """
    Triplet Loss с отбором batch hard (Hermans et al., 2017):

      L = mean_i max(0, max_{p: y_p = y_i} d(x_i, x_p) - min_{n: y_n != y_i} d(x_i, x_n) + alpha),

    d - квадрат евклидова расстояния между нормированными эмбеддингами (d = 2 - 2cos).
    Батч должен состоять из P человек по K снимков (см. PKBatchSampler в train.py).
    """

    def __init__(self, margin=0.2, soft=False):
        """soft=True - мягкий отступ log(1 + exp(d_ap - d_an)) из той же статьи Hermans et al.:
        градиент не обнуляется, меньше риск схлопывания при обучении с нуля."""
        super().__init__()
        self.margin = margin
        self.soft = soft

    def forward(self, emb, labels):
        emb = emb.float()
        d = (2 - 2 * emb @ emb.T).clamp(min=0)
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
        hardest_pos = d.masked_fill(~same | eye, float('-inf')).max(dim=1).values
        hardest_neg = d.masked_fill(same, float('inf')).min(dim=1).values
        diff = hardest_pos - hardest_neg
        losses = F.softplus(diff) if self.soft else F.relu(diff + self.margin)
        stats = {
            # доля «нарушающих» троек: d(a, n) < d(a, p) + alpha
            'active': (diff + self.margin > 0).float().mean().item(),
            'd_pos': hardest_pos.mean().item(),
            'd_neg': hardest_neg.mean().item(),
        }
        return losses.mean(), stats
