#Data augmentation functions for training the self-driving car model.
import cv2
import numpy as np


def zoom(image, max_zoom=1.3):
    #Random zoom in by a factor between 1.0 and max_zoom.
    scale = np.random.uniform(1.0, max_zoom)
    h, w = image.shape[:2]
    new_h, new_w = int(h / scale), int(w / scale)
    y0 = np.random.randint(0, h - new_h + 1)
    x0 = np.random.randint(0, w - new_w + 1)
    crop = image[y0:y0 + new_h, x0:x0 + new_w]
    return cv2.resize(crop, (w, h))


def pan(image, steering_angle, max_shift=0.1, max_shift_x=0.2, angle_per_pixel=0.004):
    #Random translation (up to 20% of width / 10% of height by default).
    h, w = image.shape[:2]
    tx = np.random.uniform(-max_shift_x, max_shift_x) * w
    ty = np.random.uniform(-max_shift, max_shift) * h
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return image, steering_angle + tx * angle_per_pixel


def rotate(image, max_angle=8):
    #Small random rotation around the image center (degrees).
    h, w = image.shape[:2]
    angle = np.random.uniform(-max_angle, max_angle)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def change_brightness(image, low=0.3, high=1.2):
    #Random brightness change by scaling the V channel in HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * np.random.uniform(low, high), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def flip(image, steering_angle):
    #Horizontal flip, the steering angle is reversed
    return cv2.flip(image, 1), -steering_angle


def random_augment(image, steering_angle, p=0.5):
    #Randomly apply each augmentation with probability p
    if np.random.rand() < p:
        image = zoom(image)
    if np.random.rand() < p:
        image, steering_angle = pan(image, steering_angle)
    if np.random.rand() < p:
        image = rotate(image)
    if np.random.rand() < p:
        image = change_brightness(image)
    if np.random.rand() < p:
        image, steering_angle = flip(image, steering_angle)
    return image, steering_angle


# Preview the augmentations on a single image (for testing)
if __name__ == '__main__':
    import sys
    import matplotlib.pyplot as plt

    img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    titles = ['Original', 'Zoom', 'Pan', 'Rotate', 'Brightness', 'Flip']
    outs = [img, zoom(img), pan(img, 0.0)[0], rotate(img),
            change_brightness(img), flip(img, 0.0)[0]]
    for ax, t, o in zip(axs.ravel(), titles, outs):
        ax.imshow(o)
        ax.set_title(t)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('../plots/augmentation_preview.png', dpi=150)
    print('Saved ../plots/augmentation_preview.png')
    plt.show()