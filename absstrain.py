from HDF5_Load import *
from loadnpy import *

def calculate_abs_strain_per_channel(data):
    abs_strain = np.abs(data)
    average_abs_strain = np.mean(abs_strain, axis=1)
    return average_abs_strain

def plot_abs_strain(average_abs_strain, title, img_path, plots=False, save=False, dx=50):
    fig, ax = plt.subplots()
    plot = ax.plot(average_abs_strain)
    ax.set_xlabel('Channel')
    ax.set_ylabel('Nanostrain [nε]')
    ax.set_title(f'Average Absolute Nanostrain - {title}')
    def chan_to_meters(x):
        x = np.asarray(x, dtype=float)
        return x * dx
    def meters_to_chan(x):
        x = np.asarray(x, dtype=float)
        return x / dx if dx != 0 else x
    secax = ax.secondary_xaxis('top', functions=(chan_to_meters, meters_to_chan))
    secax.set_xlabel('Distance [m]')
    #tight layout
    plt.tight_layout()
    if save:
        output_dir = Path(img_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_dir / f"{title}.png", dpi=300)
    if plots:
        plt.show()


if __name__ == "__main__":
    factors_df = pd.read_csv(r"E:\DAS_Data\dataset_factors.csv")
    Folder = r"E:\DAS GIT\DASFusion2\SET 2\ORIGINAL\norm images"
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
        filtered_data_list = []
        for file in files:
            print(f"  Processing file: {file.name}")
            data = npy_load(file)
            data = calculate_abs_strain_per_channel(data)
            filtered_data_list.append(data)
        filtered_data_list = np.concatenate(filtered_data_list, axis=0)
        plot_abs_strain(filtered_data_list, title=f"Absolute Strain - {cable}", img_path=f"E:/DAS_Data/abs_strain_images/{cable}", plots=False, save=True,dx = dx)
