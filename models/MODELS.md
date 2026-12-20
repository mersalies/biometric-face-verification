# Модели и веса

| Файл | Класс (`model.py`, `--arch`) | Эмбеддинг | Параметров | Кропы | Происхождение |
|---|---|---|---|---|---|
| `facenet_vggface2.pth` | `FaceNetVGGFace2` (`facenet`) | 512 | 23,5 млн | `fixed` | **Готовая модель, используется в программе.** InceptionResnetV1 (FaceNet, Schroff et al., 2015), обучена D. Sandberg на полном VGGFace2 (3,3 млн снимков, 9 131 человек). Источник: facenet-pytorch 2.6.0, файл `20180402-114759-vggface2.pt` (github.com/timesler/facenet-pytorch, releases v2.2.9). Сохранена без классификационного слоя. |
| `face_model_epoch_{5,10,15,20}.pth` | `StrongerFaceModel` (`stronger`) | 128 | 4,9 млн | `legacy` | Собственная модель учебного проекта (август 2025): свёртка 7×7 и три остаточных блока, Triplet Loss со случайными тройками, отступ 1.0, Adam 1e-3, 20 эпох. |
| `v1_face_model.pth` | `Face_model` (`v1`) | 128 | 0,4 млн | `legacy` | Первая собственная модель (коммит 85881d5, 03.08.2025): три свёртки без остаточных связей. |

**Кропы `legacy`.** Собственные модели обучались на кропах, испорченных ошибкой исходного кода
(`to_pil_image` поверх тензора в [−1, 1], переполнение uint8). Для честной оценки этих весов
предобработка воспроизводит ту же ошибку (см. `preprocess.py`).

**Не обучалась.** `ResNet34Face` (`resnet34`) с batch hard Triplet Loss: код (`train.py`, `train_gpu.sh`)
готов и проверен на коротком прогоне, но полное обучение не проводилось, весов нет.

## Контрольные суммы (SHA-256)

```
d5ba4972ad27c4dd0324f6a45e6094a6d91d6758d7391dd4e314f36312f3c285  facenet_vggface2.pth
4ae413b61a7c92afe89c6f807df904793f698accd5baf4a2bb178dfc5aaed209  face_model_epoch_20.pth
299176aca5e263d251ebc2a9b1a66f3f2e7f6fb29c5c5e165d734a5fb1e075dc  face_model_epoch_10.pth
9b5f77abf0b11191a85cfdb848b77e0f6145199bea7e077b2cc981ffef94809a  face_model_epoch_15.pth
721f85793497e922cda47872cd46b65deb65ccb12d57072a0a8c74111a797433  face_model_epoch_5.pth
004b64e137085853cd07548b532acc1cf088e93a38b576b7e94e64dff0f3a88b  v1_face_model.pth
```

## Лицензии
facenet-pytorch распространяется по лицензии MIT. Набор VGGFace2, на котором обучены веса FaceNet,
разрешён только для некоммерческих исследований, учебной работы это не касается.
