import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.skip = nn.Sequential()
        if in_channels != out_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)

class StrongerFaceModel(nn.Module):
    def __init__(self, embedding_size=128):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        self.layer2 = ResidualBlock(64, 128, stride=2)
        self.layer3 = ResidualBlock(128, 256, stride=2)
        self.layer4 = ResidualBlock(256, 512, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(512, embedding_size)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)





class Face_model(nn.Module):
    """Первая (неглубокая) версия модели из коммита 85881d5: три свёртки без остаточных связей."""

    def __init__(self, embedding_size=128):
        super(Face_model, self).__init__()
        self.convnet = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.embedding = nn.Linear(256, embedding_size)

    def forward(self, x):
        x = self.convnet(x)
        x = x.view(x.size(0), -1)
        x = self.embedding(x)
        return F.normalize(x, p=2, dim=1)


class ResNet34Face(nn.Module):
    """
    Модель эмбеддинга по образцу ResNet-34:
    свёртка 7x7, четыре группы остаточных блоков (3, 4, 6, 3 блока; 64, 128, 256, 512 каналов),
    глобальное усредняющее объединение, полносвязный слой размерности d, L2-нормировка.
    Обучается с нуля (без предобученных весов).
    """

    def __init__(self, embedding_size=128):
        super().__init__()
        from torchvision.models import resnet34
        self.net = resnet34(weights=None)
        self.net.fc = nn.Linear(512, embedding_size)
        # BN перед нормировкой центрирует признаки: без него у случайно инициализированной сети
        # все эмбеддинги лежат почти в одной точке сферы и batch hard схлопывается в f(x) = const
        self.bn = nn.BatchNorm1d(embedding_size)

    def forward(self, x):
        return F.normalize(self.bn(self.net(x)), p=2, dim=1)


class FaceNetVGGFace2(nn.Module):
    """
    Готовая FaceNet (InceptionResnetV1) из facenet-pytorch, обученная на полном VGGFace2
    (3,3 млн снимков, 9 131 человек). Эмбеддинг 512. Используется только как ориентир
    (верхняя граница), чтобы показать влияние объёма обучающих данных.
    Веса: models/facenet_vggface2.pth (без классификационного слоя).
    """

    def __init__(self, embedding_size=512):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1
        self.net = InceptionResnetV1(pretrained=None, classify=False)

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


ARCHS = {'stronger': StrongerFaceModel, 'v1': Face_model, 'resnet34': ResNet34Face,
         'facenet': FaceNetVGGFace2}
