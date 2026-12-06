import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_preprocessing import load_image, preprocess
from evaluation import plot_history
from model import build_model

COLUMNS = ['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']


def load_data(data_dir):
    df = pd.read_csv(os.path.join(data_dir, 'driving_log.csv'), header=None, names=COLUMNS)
    filenames = df['center'].str.replace('\\', '/').str.split('/').str[-1]
    paths = [os.path.join(data_dir, 'IMG', f) for f in filenames]
    return np.array(paths), df['steering'].values


def batch_generator(paths, angles, batch_size):
    while True:
        idx = np.random.choice(len(paths), batch_size)
        images = np.array([preprocess(load_image(paths[i])) for i in idx])
        yield images, angles[idx]


def main(data_dir, epochs=10, batch_size=32):
    paths, angles = load_data(data_dir)
    x_train, x_val, y_train, y_val = train_test_split(paths, angles, test_size=0.2, random_state=42)

    model = build_model()
    history = model.fit(
        batch_generator(x_train, y_train, batch_size),
        steps_per_epoch=len(x_train) // batch_size,
        validation_data=batch_generator(x_val, y_val, batch_size),
        validation_steps=len(x_val) // batch_size,
        epochs=epochs,
    )

    model.save('models/model.h5')
    plot_history(history)


if __name__ == '__main__':
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    main(sys.argv[1], epochs)
