from HDF5_Load import *
from matplotlib import pyplot as plt
import os
import pandas as pd
import gc
from collections import defaultdict

def npy_load(file):
    data = np.load(file)
    return data

def plot_strain(datalist,fs,dx,cable=None,path = None, cf=1, tf=1):
    datalist = np.concatenate(datalist, axis=0)
    datalist = np.abs(datalist)
    datalist = datalist[:, :]
    datalist = np.clip(datalist, np.percentile(datalist, 1), np.percentile(datalist, 99))
    datalist = datalist.T
    fig, ax = plt.subplots()
    im = ax.imshow(datalist, aspect='auto', origin='lower',cmap = 'jet' , 
                    extent=[0, datalist.shape[1]*cf, 0, datalist.shape[0]/fs*tf])
    ax.set_xlabel('Channel')
    ax.set_ylabel('Time [s]')
    ax.set_title(f'Absolute nanostrain - {cable}' if cable else 'Absolute nanostrain')
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Nanostrain [nε]')
    def chan_to_meters(x):
        x = np.asarray(x, dtype=float)
        return x * dx
    def meters_to_chan(x):
        x = np.asarray(x, dtype=float)
        return x / dx if dx != 0 else x
    secax = ax.secondary_xaxis('top', functions=(chan_to_meters, meters_to_chan))
    secax.set_xlabel('Distance [m]')
    plt.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, dpi=300, bbox_inches='tight')
    #plt.show()



Folder = r"E:\DAS GIT\DASFusion2\SET 2\ORIGINAL FILTERED 3\norm images filtered original2"
factors_df = pd.read_csv(r"E:\DAS_Data\dataset_factors.csv")

resampled = False

cables = defaultdict(list)
for file in Path(Folder).iterdir():
    if file.is_file():
        cable = file.name.split("_", 1)[0]
        cables[cable].append(file)
for cable, files in cables.items():
    files = sorted(files, key=lambda f: int(f.stem.split("part")[-1]))
    print(f"Processing cable: {cable}")
    datalist = []
    factors_row = factors_df[factors_df['name'] == cable]
    dx = float(factors_row['dx'].values[0])
    fs = float(factors_row['fs'].values[0])
    if resampled:
        cf = float(factors_row['channel_factor'].values[0])
        tf = float(factors_row['time_factor'].values[0])
    else:
        cf = 1
        tf = 1
    for file in files:
        print(f"  Processing file: {file.name}")
        data = npy_load(file)
        datalist.append(data)
        del data
        gc.collect()  # Force garbage collection to free memory
    path = f"E:\\DAS_Data\\plots\\{cable}.png"
    plot_strain(datalist,fs=fs,dx=dx,cable=cable,path=path, cf=cf, tf=tf)