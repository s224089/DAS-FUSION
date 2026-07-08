from HDF5_Load import *
from PSD import *
from Histograms import *
from statistics_utils import *
from sta_lta_algo import *
import gc
from collections import defaultdict
import pandas as pd
from scipy.signal import filtfilt, butter


def npy_load(file):
    data = np.load(file)
    return data


def filter_data(data, fs, lowcut=0.1, highcut=10,type='bandpass', order=4):
    """
    Filter the data using a Butterworth filter.
    """
    nyquist = 0.5 * fs
    # Convert the cutoff frequencies to the Nyquist frequency
    low = lowcut / nyquist
    high = highcut / nyquist
    #if lowcut or highcut is outside the range use either lowpass or highpass filter
    if low >= 1 and high >= 1:
        filtered_data = data
    else:
        if type == 'bandpass':
            if low <= 0:
                b, a = butter(order, high, btype='low')
            elif high >= 1:
                b, a = butter(order, low, btype='high')
            else:
                b, a = butter(order, [low, high], btype='band')
        elif type == 'lowpass':
            b, a = butter(order, high, btype='low')
        elif type == 'highpass':
            b, a = butter(order, low, btype='high')
        filtered_data = filtfilt(b, a, data, axis=1)
    return filtered_data


if __name__ == "__main__":
    #Define if resampled or original
    resampled = False
    if resampled:
        factors_df = pd.read_csv(r"E:\DAS_Data\dataset_factors.csv")
    else:
        factors_df = pd.read_csv(r"E:\DAS_Data\dataset_factors.csv")

    Folder = r"E:\DAS_Data\norm images"
    cables = defaultdict(list)
    #Get all files and group them by cable name
    for file in Path(Folder).iterdir():
        if file.is_file():
            cable = file.name.split("_", 1)[0]
            cables[cable].append(file)
    #Define lists to store statistics for each cable
    names_list = []
    dx_list = []
    fs_list = []
    mean_list = []
    std_list = []
    max_val_list = []
    min_val_list = []
    low_list = []
    high_list = []
    for cable, files in cables.items():
        #Make sure the files are sorted by part number which is the last part of the file
        files = sorted(files, key=lambda f: int(f.stem.split("part")[-1]))
        print(f"Processing cable: {cable}")
        #get dx, fs, channel_factor, time_factor for this cable from the factors_df
        factors_row = factors_df[factors_df['name'] == cable]
        dx = float(factors_row['dx'].values[0])
        fs = float(factors_row['fs'].values[0])
        if resampled:
            channel_factor = float(factors_row['channel_factor'].values[0])
            time_factor = float(factors_row['time_factor'].values[0])
        else:
            channel_factor = 1
            time_factor = 1
        #Handle resampling
        pxx_list = []
        pxx_list_filt = []
        filtered_data_list = []
        gc.collect()  # Force garbage collection to free memory
        for file in files:
            #load each file
            print(f"  Processing file: {file.name}")
            data = npy_load(file)
            #get the PSD for the unfiltered data
            multi_Pxx, multi_f = PSD_standard_multi_channel(data,  fs=fs/time_factor, nperseg=1024)
            gc.collect()
            pxx_list.append(multi_Pxx)
            del multi_Pxx
            gc.collect()  # Force garbage collection to free memory
            if resampled==False:
                #filter the data for frequencies below 0.1 Hz and above 10 Hz
                lowcut, highcut = 10, 80
                data_filt = filter_data(data, fs, lowcut=lowcut, highcut=highcut, type='bandpass', order=4)
                del data
                gc.collect()  # Force garbage collection to free memory
                #get the PSD for the filtered data
                multi_Pxx_filt, multi_f_filt = PSD_standard_multi_channel(data_filt, fs=fs/time_factor, nperseg=1024)
                gc.collect()
                pxx_list_filt.append(multi_Pxx_filt)
                #Create a full filtered dataimage
                filtered_data_list.append(data_filt)
                del data_filt
                gc.collect()  # Force garbage collection to free memory
            else:
                del data
            gc.collect()  # Force garbage collection to free memory
        #Plot and save the PSD plots for the unfiltered data
        psdplot(pxx_list, dx, channel_factor, multi_f, title=f"{cable}", save=True, plot=False, path=r"E:\DAS_Data\PSD_original")
        psdplot_average(pxx_list, dx, channel_factor, multi_f, title=f"{cable}", save=True, plot=False, path=r"E:\DAS_Data\Average_PSD_original")
        psdplot_average_acros_freq(pxx_list, dx, channel_factor, multi_f, title=f"{cable}", save=True, plot=False, path=r"E:\DAS_Data\Average_PSD_freq_original")
        del pxx_list
        gc.collect()  # Force garbage collection to free memory

        if resampled==False:
            #Plot and save the PSD plots for the filtered data
            psdplot(pxx_list_filt, dx, channel_factor, multi_f_filt, title=f"{cable} Original filtered with parameters {lowcut}-{highcut} Hz", save=True, plot=False, path=r"E:\DAS_Data\PSD\PSD2_original_filtered", highcut=highcut, lowcut=lowcut)
            psdplot_average(pxx_list_filt, dx, channel_factor, multi_f_filt, title=f"{cable} Original filtered with parameters {lowcut}-{highcut} Hz", save=True, plot=False, path=r"E:\DAS_Data\PSD\Average_PSD_original_filtered", highcut=highcut, lowcut=lowcut)
            psdplot_average_acros_freq(pxx_list_filt, dx, channel_factor, multi_f_filt, title=f"{cable} Original filtered with parameters {lowcut}-{highcut} Hz", save=True, plot=False, path=r"E:\DAS_Data\PSD\Average_PSD_freq_original_filtered", highcut=highcut, lowcut=lowcut)
            del pxx_list_filt
            gc.collect()  # Force garbage collection to free memory

            #save the filtered data as a full image
            for i in range(len(filtered_data_list)):
                image_path = image_save_full(filtered_data_list[i], dir=r"E:\DAS_Data\norm images filtered original2", filename=f"{cable}_fullscale_part{i}.npy")

            #Stack into a full image
            filtered_concatenated_data = np.concatenate(filtered_data_list, axis=0)
            del filtered_data_list
            gc.collect()  # Force garbage collection to free memory
            #get statistics for the filtered data
            mean, std, max_val, min_val, low, high = calculate_statistics(filtered_concatenated_data, q = 0.05)
            gc.collect()  # Force garbage collection to free memory
            #save the statistics to a csv file
            names_list.append(cable)
            dx_list.append(dx)
            fs_list.append(fs)
            mean_list.append(mean)
            std_list.append(std)
            max_val_list.append(max_val)
            min_val_list.append(min_val)
            low_list.append(low)
            high_list.append(high)

    if resampled==False:
        df = pd.DataFrame({
            'name': names_list,
            'dx': dx_list,
            'fs': fs_list,
            'mean': mean_list,
            'std': std_list,
            'max_val': max_val_list,
            'min_val': min_val_list,
            'low': low_list,
            'high': high_list
        })
        df.to_csv(rf"E:\DAS_Data\stats_original.csv", index=False)