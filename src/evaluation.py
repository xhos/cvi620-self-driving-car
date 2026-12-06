import matplotlib.pyplot as plt


def plot_history(history, out_path='plots/loss.png'):
    plt.figure()
    plt.plot(history.history['loss'], label='Training')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    plt.savefig(out_path)
    plt.close()
