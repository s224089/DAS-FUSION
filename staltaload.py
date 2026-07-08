from HDF5_Load import *
from sta_lta_algo import *
import gc
from collections import defaultdict
import pandas as pd
from loadnpy import npy_load
from scipy.ndimage import label

#For original data 
if __name__ == "__main__":
    factors_df = pd.read_csv(r"E:\DAS_Data\dataset_factors.csv")
    Folder = r"E:\DAS GIT\DASFusion2\SET 1\ORIGINAL FILTERED 3\place"
    cables = defaultdict(list)
    for file in Path(Folder).iterdir():
        if file.is_file():
            cable = file.name.split("_", 1)[0]
            cables[cable].append(file)
    for cable, files in cables.items():
        files = sorted(files, key=lambda f: int(f.stem.split("part")[-1]))
        print(f"Processing cable: {cable}")
        #get dx, fs, channel_factor, time_factor for this cable from the factors_df
        factors_row = factors_df[factors_df['name'] == cable]
        dx = float(factors_row['dx'].values[0])
        fs = float(factors_row['fs'].values[0])
        channel_factor = 1
        time_factor = 1
        sta_t = int(0.5 * fs)
        lta_t = int(40 * fs)
        threshold = 2
        sta_lta_list = []
        for file in files:
            print(f"  Processing file: {file.name}")
            data = npy_load(file)
            detection_values = single_channel_sta_lta(data, sta_t=sta_t, lta_t=lta_t)
            del data  # Free memory
            gc.collect()  # Force garbage collection
            thresholded = thresholding_binary(detection_values, threshold=threshold)
            del detection_values  # Free memory
            gc.collect()  # Force garbage collection
            sta_lta_list.append(thresholded)
        min_channel_detections = 10/dx #minimum is 10 meters
        min_time_detections = 0.05*fs #minimum is 0.2 seconds
        #filtered = filter_vertical_runs(sta_lta_list, min_size=min_channel_detections)
        filtered = np.concatenate(sta_lta_list, axis=0)
        filtered = np.asarray(filtered, dtype=bool)
        del sta_lta_list  # Free memory
        gc.collect()  # Force garbage collection
        #filtered = filter_horizontal_runs(filtered, min_size=min_time_detections)

        sta_lta_plot(filtered, sta_t=sta_t, lta_t=lta_t, channel_factor=channel_factor, dx=dx, fs=fs, time_factor=time_factor, threshold=threshold, path=r"E:\DAS_Data\sta_lta_plots_original", plot_title=f"STA_LTA for {cable}", plot=False, save=True)
        del filtered  # Free memory
        gc.collect()  # Force garbage collection

