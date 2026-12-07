import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

#paths (adjust path as needed)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))
IMG_DIR = os.path.join(DATA_DIR, 'IMG', 'IMG')

COLUMNS = ['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']


#loading data
def _leaf(path):
    #keep only the file name (the simulator stores as absolute Windows paths)
    return os.path.basename(str(path).replace('\\', '/').strip())

def load_driving_log(data_dir=DATA_DIR, img_dir=IMG_DIR):
    #Read driving_log.csv and return (image_paths, steering_angles)
    csv_path = os.path.join(data_dir, 'driving_log.csv')
    df = pd.read_csv(csv_path, names=COLUMNS)

    #drop a header row if one is present
    df['steering'] = pd.to_numeric(df['steering'], errors='coerce')
    df = df.dropna(subset=['steering'])

    paths = np.array([os.path.join(img_dir, _leaf(p)) for p in df['center']])
    angles = df['steering'].values.astype(np.float32)
    return paths, angles



# Reviewing and balancing the dataset
def plot_steering_histogram(angles, num_bins=25, samples_per_bin=None,
                            title='Steering angle distribution', save_path=None):
    hist, bins = np.histogram(angles, num_bins)
    centers = (bins[:-1] + bins[1:]) * 0.5

    plt.figure(figsize=(6, 4))
    plt.bar(centers, hist, width=0.05)
    if samples_per_bin is not None:
        plt.plot((np.min(angles), np.max(angles)),
                 (samples_per_bin, samples_per_bin), color='red')
    plt.title(title)
    plt.xlabel('Steering angle')
    plt.ylabel('Number of samples')
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def balance_data(paths, angles, num_bins=25, samples_per_bin=1000, seed=42):
    #Cap the number of samples in each steering-angle bin.
    rng = np.random.default_rng(seed)
    _, bins = np.histogram(angles, num_bins)

    remove_idx = []
    for j in range(num_bins):
        in_bin = [i for i, a in enumerate(angles)
                  if bins[j] <= a <= bins[j + 1]]
        rng.shuffle(in_bin)
        remove_idx.extend(in_bin[samples_per_bin:])

    keep = np.ones(len(angles), dtype=bool)
    keep[remove_idx] = False
    print(f'Total: {len(angles)} | Removed: {len(remove_idx)} | '
          f'Remaining: {keep.sum()}')
    return paths[keep], angles[keep]


def split_data(paths, angles, test_size=0.2, seed=42):
    #Train / validation split (augmentation is applied to train only)
    return train_test_split(paths, angles, test_size=test_size,
                            random_state=seed)




if __name__ == '__main__':
    NUM_BINS = 25
    SAMPLES_PER_BIN = 1000
    PLOTS_DIR = os.path.join(SRC_DIR, '..', 'plots')

    paths, angles = load_driving_log()
    print(f'Loaded {len(paths)} samples')
    print('First image path:', paths[0])
    print('File exists:', os.path.exists(paths[0]))

    plot_steering_histogram(angles, NUM_BINS, SAMPLES_PER_BIN,
                            title='Before balancing',
                            save_path=os.path.join(PLOTS_DIR, 'hist_before.png'))

    paths, angles = balance_data(paths, angles, NUM_BINS, SAMPLES_PER_BIN)
    plot_steering_histogram(angles, NUM_BINS, SAMPLES_PER_BIN,
                            title='After balancing',
                            save_path=os.path.join(PLOTS_DIR, 'hist_after.png'))

    X_train, X_val, y_train, y_val = split_data(paths, angles)
    print(f'Training samples: {len(X_train)} | Validation samples: {len(X_val)}')