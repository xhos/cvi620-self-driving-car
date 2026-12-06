import sys

import cv2
import matplotlib.pyplot as plt


def load_image(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255.0
    return img


def plot_preprocessing(path, out_path='plots/preprocessing.png'):
    original = load_image(path)
    processed = preprocess(original)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].imshow(original)
    axes[0].set_title('Original')
    axes[1].imshow(processed)
    axes[1].set_title('Preprocessed (YUV)')
    for ax in axes:
        ax.axis('off')

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot_preprocessing(sys.argv[1])
