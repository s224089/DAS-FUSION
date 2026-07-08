import numpy as np
import matplotlib.pyplot as plt
from HDF5_Load import *
def calculate_statistics(data,q=0.01):
    mean = np.mean(data)
    std = np.std(data)
    max_val = np.max(data)
    min_val = np.min(data)
    low, high = np.quantile(data, [q, 1-q])
    return mean, std, max_val, min_val, low, high

