import os
import sys

import numpy as np
import pandas as pd

from batching import batch_generator
from data_loading import balance_data, load_driving_log, split_data
from evaluation import plot_history
from model import build_model


def load_recording(data_dir, correction=0.2):
    paths, angles = load_driving_log(data_dir, os.path.join(data_dir, 'IMG'))
    angles = pd.Series(angles).rolling(7, center=True, min_periods=1).mean().values

    left = np.char.replace(paths.astype(str), 'center_', 'left_')
    right = np.char.replace(paths.astype(str), 'center_', 'right_')

    all_paths = np.concatenate([paths, left, right])
    all_angles = np.concatenate([angles, angles + correction, angles - correction])
    return all_paths, np.clip(all_angles, -1, 1)


def main(data_dirs, epochs=25, batch_size=32):
    recordings = [load_recording(d) for d in data_dirs]
    paths = np.concatenate([p for p, _ in recordings])
    angles = np.concatenate([a for _, a in recordings])

    paths, angles = balance_data(paths, angles, samples_per_bin=400)
    x_train, x_val, y_train, y_val = split_data(paths, angles)

    model = build_model()
    history = model.fit(
        batch_generator(x_train, y_train, batch_size, is_training=True),
        steps_per_epoch=300,
        validation_data=batch_generator(x_val, y_val, batch_size, is_training=False),
        validation_steps=len(x_val) // batch_size,
        epochs=epochs,
    )

    model.save('models/model.h5')
    plot_history(history)


if __name__ == '__main__':
    main(sys.argv[1:])
