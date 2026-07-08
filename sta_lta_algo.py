from scipy import ndimage
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import detrend
import os
from HDF5_Load import *
from scipy.ndimage import label
import gc
def single_channel_sta_lta(data, sta_t, lta_t):
    data = np.abs(data)
    sta = ndimage.uniform_filter1d(data, size=sta_t, axis=1, mode="reflect")
    lta = ndimage.uniform_filter1d(data, size=lta_t, axis=1, mode="reflect")
    detections = sta / (lta + 1e-12)
    return detections


def thresholding_binary(result, threshold):
    result[result <= threshold] = 0
    result[result > threshold] = 1
    return result



def sta_lta_plot(data, sta_t, lta_t, channel_factor,dx, fs, time_factor, threshold=3.5, path=None, plot_title=None, plot=False, save=False):
    fig, ax = plt.subplots()
    im = ax.imshow(data.T, aspect='auto', origin='lower',cmap = 'gray' , 
                    extent=[0, data.shape[0]*channel_factor, 0, data.shape[1]/fs*time_factor])
    ax.set_xlabel('Channel')
    ax.set_ylabel('Time [s]')
    ax.set_title(f'STA/LTA Detections: {plot_title}')
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Detections')
    stats_text = f"sta_t: {sta_t}\nlta_t: {lta_t}\nthreshold: {threshold}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, va='top', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'),)
    def chan_to_meters(x):
        x = np.asarray(x, dtype=float)
        return x * dx
    def meters_to_chan(x):
        x = np.asarray(x, dtype=float)
        return x / dx if dx != 0 else x
    secax = ax.secondary_xaxis('top', functions=(chan_to_meters, meters_to_chan))
    secax.set_xlabel('Distance [m]')
    if save:
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_dir / f"{plot_title}.png", dpi=300)
    if plot:
        plt.show()


def filter_vertical_runs(data, min_size):
    img = np.concatenate(data, axis=0)
    img = np.asarray(img, dtype=bool)
    del data
    gc.collect()
    out = np.zeros(img.shape, dtype=bool)
    for j in range(img.shape[1]):
        col = img[:, j]
        labels, n = label(col)
        for k in range(1, n + 1):
            mask = labels == k
            if mask.sum() >= min_size:
                out[:, j][mask] = 1
    return out

def filter_horizontal_runs(img, min_size):
    img = np.asarray(img, dtype=bool)
    out = np.zeros(img.shape, dtype=bool)
    for i in range(img.shape[0]):
        row = img[i, :]
        labels, n = label(row)
        for k in range(1, n + 1):
            mask = labels == k
            if mask.sum() >= min_size:
                out[i, :][mask] = 1
    return out