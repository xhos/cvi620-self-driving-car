#Batching the dataset for training and validation
import cv2
import numpy as np

from augmentation import random_augment
from data_preprocessing import preprocess


def load_image(path):
    #loads BGR and converts to RGB
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


#divides the dataset into batches and applies preprocessing and augmentation if training
def batch_generator(image_paths, steering_angles, batch_size, is_training):
    num_samples = len(image_paths)
    while True:
        order = np.random.permutation(num_samples)   # reshuffle every pass
        for start in range(0, num_samples, batch_size):
            idx = order[start:start + batch_size]
            batch_imgs, batch_angles = [], []
            for i in idx:
                img = load_image(image_paths[i])
                angle = steering_angles[i]
                if is_training:
                    img, angle = random_augment(img, angle) #augmentation only for training
                batch_imgs.append(preprocess(img))
                batch_angles.append(angle)
            yield (np.asarray(batch_imgs, dtype=np.float32),
                   np.asarray(batch_angles, dtype=np.float32))
