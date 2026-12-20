'''
Единые настройки для модели, обучения, оценки и верификации.
'''

from torchvision import transforms

#     ---- Обработка изображений -----
# Вход модели: кроп лица 160x160, пиксели приводятся к [-1, 1]
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

BATCH_SIZE = 32
EMBEDDING_SIZE = 128                # для собственных моделей; у FaceNet всегда 512
VAL_DIR = 'data/processed/fixed/vggface2_sub'

#     ---- Модель для программы верификации (main.py) -----
# Готовые профили: модель, режим кропа и порог, выбранный по LFW (results/lfw_*/metrics.json).
# Порог - на квадрат расстояния d = ||f(x1) - f(x2)||^2, d in [0, 4].
PROFILES = {
    # FaceNet (InceptionResnetV1), обучена на полном VGGFace2. Порог - по критерию tau*
    # критерий выбора порога: максимум TAR при FAR <= 0.1% на LFW (TAR = 98.7%).
    'facenet': dict(arch='facenet', path='models/facenet_vggface2.pth', mode='fixed', threshold=1.072),
    # Собственная модель (эпоха 20). Веса обучены на кропах с ошибкой исходного кода -> 'legacy'.
    # При FAR <= 0.1% пропускает лишь 1.4% «своих», поэтому взят порог при FAR = 10% (TAR = 60%).
    'own': dict(arch='stronger', path='models/face_model_epoch_20.pth', mode='legacy', threshold=0.126),
}
PROFILE = 'facenet'

MODEL_ARCH = PROFILES[PROFILE]['arch']
MODEL_PATH = PROFILES[PROFILE]['path']
PREPROCESS_MODE = PROFILES[PROFILE]['mode']
THRESHOLD = PROFILES[PROFILE]['threshold']

#     ---- Верификация -----
TEMPLATE_DIR = f'templates/{PROFILE}'   # шаблоны templates/<профиль>/<user>/*.pt (у моделей разные эмбеддинги)
MIN_MATCHES = 3                     # m в правиле m из n
