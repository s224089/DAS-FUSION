from HDF5_Load import *
import matplotlib.pyplot as plt
import os


def histogram_multi_channel(data, img_path,  plot=False, bins=50, title='', save=False):
    plt.figure()
    plt.hist(data.ravel(), bins=bins, density=True)
    plt.xlabel('Amplitude [Nanostrain]')
    plt.ylabel('Density')
    plt.title(title)
    plt.grid()
    plt.tight_layout()
    if plot:
        plt.show()
    if save:
        os.makedirs(img_path, exist_ok=True)
        plt.savefig(f"{img_path}/{title}.png")
    plt.close()
    return 

