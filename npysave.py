from HDF5_Load import *
from Histograms import *
from statistics_utils import *
import pandas as pd




if __name__ == "__main__":
    
    #Define if the data is original or resampled
    Resampled = False


    Folder = r"E:\DAS_Data\raw_data"


    #Define lists for collecting statistics 
    dx_list = []
    fs_list = []
    channel_factor_list = []
    time_factor_list = []
    names_list = []
    time_list = []
    mean_list = []
    std_list = []
    max_val_list = []
    min_val_list = []
    low_list = []
    high_list = []

    for loaders in Loaders.keys():
        #Target subfolder based on the loader name
        subfolder = Path(Folder) / loaders
        #Handling of microseismic dataset where different loaders are used on the same file
        if '_' in subfolder.name:
            dataset_name = subfolder.name.split('_')[0]
        else:
            dataset_name = subfolder.name
        #Update subfolder to point to the dataset name
        subfolder = Path(Folder) / dataset_name
        #Skip if the dataset folder does not exist
        if not subfolder.exists():
            print(f"Dataset folder {subfolder} does not exist. Skipping.")
            continue
        print(f"  Loading folder: {subfolder.name}")
        #Get the loader function based on the loader name
        loader = Loaders[loaders]
        #Load all files in the subfolder
        data, gl, dx, fs, rawunit, lambda0, n = load_multiple_files(subfolder, loader)
        #Stack the data
        data = data_stack(data)
        #Get the length of the data in seconds
        time = data.shape[1] / fs
        #required length 120 s
        number = int(120 * fs)
        #If the data is longer than the required length cut if off
        if data.shape[1] > number:
            data = data[:, :number]
        #Channel and timefactors for original
        channel_factor = 1
        time_factor = 1
        #Resample the data to the target sampling frequency and spatial resolution
        if Resampled:
            data, channel_factor, time_factor = data_resample(data, original_fs=fs, target_fs=25, original_dx=dx, target_dx=50)
        #Append the statistics to the lists
        time_list.append(time)
        dx_list.append(dx)
        fs_list.append(fs)
        channel_factor_list.append(channel_factor)
        time_factor_list.append(time_factor)
        names_list.append(dataset_name)
        #Specify the size of the data to be saved, 1000000 is used to target all data since its cut off at 120 s
        desired_x = int(100)
        desired_y = int(1000000)
        #Convert the data to nanostrain using the unit conversion function
        data = unit_conversion(data, rawunit, fs=fs, lambda0=lambda0, n=n, L=gl)
        #get statistics for this dataset and make a histogram of the data
        histogram_multi_channel(data, img_path=r"E:\DAS_Data\histograms_norm", plot=False, bins=500, title=f"{dataset_name} Multi-Channel Histogram", save=True)
        mean, std, max_val, min_val, low, high = calculate_statistics(data, q = 0.05)
        #Append the statistics to the lists
        mean_list.append(mean)
        std_list.append(std)
        max_val_list.append(max_val)
        min_val_list.append(min_val)
        low_list.append(low)
        high_list.append(high)
        #Split the data into chunks of desired_channels and save each chunk as a .npy file
        data = datasplitting_2(data, desired_channels = desired_x)
        for i in range(len(data)):
            image_path = image_save_full(data[i], dir=r"E:\DAS_Data\norm images", filename=f"{dataset_name}_fullscale_part{i}.npy")

    df = pd.DataFrame({
        'name': names_list,
        'dx': dx_list,
        'fs': fs_list,
        'channel_factor': channel_factor_list,
        'time_factor': time_factor_list,
        'time': time_list,
        'mean': mean_list,
        'std': std_list,
        'max_val': max_val_list,
        'min_val': min_val_list,
        'low': low_list,
        'high': high_list
    })
    df.to_csv(r"E:\DAS_Data\dataset_factors.csv", index=False)


