# For Interactive plot, comment the next two lines.
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from your import Your
import sys



######################################################################################################
filename = str(sys.argv[1]) # Getting filename as an argument
fil = Your(filename) # Opening the file with Your Unified Reader (Your)
print("---Header Information---")
print(fil.your_header) # Printing of header info
n_channels = fil.your_header.nchans # Number of frequency Channels
n_samples = fil.your_header.nspectra # Number of samples in the file
data = fil.get_data(nstart=0, nsamp=n_samples) # Getting the data from the file
######################################################################################################



# Winsorizing (or) Cleaning the data by clipping the extreme values ##################################
top_n_percent = 1.5 # How much percentage of high values to clip?
bottom_n_percent = 1.0 # How much percentage of low values to clip? 
# Calculating lower and upper limit
upper_limit = np.percentile(data, 100-top_n_percent)
lower_limit = np.percentile(data, bottom_n_percent)
# upper_limit = np.percentile(data, 100-top_n_percent, axis=0)
# lower_limit = np.percentile(data, bottom_n_percent, axis=0)
# for ch in range(n_channels):
#     data[:, ch] = np.clip(data[:, ch], lower_limit[ch], upper_limit[ch])
    # mask = data[:, ch] > upper_limit[ch]
    # data[mask, ch] = np.median(data[:, ch])
data = np.clip(data, lower_limit, upper_limit) # Clipping of the data
######################################################################################################



# Correcting for Dispersion Measure by Intergral Shift of the samples ################################
fch1 = fil.your_header.fch1 # Frequency of the first frequency channel
foff = fil.your_header.foff # Bandwidth of each frequency channel
tsamp = fil.your_header.tsamp # Time resoultion of the data (or) Interval between the samples
DM = 26.833 # Dispersion Measure
# DM = float(sys.argv[3]) if len(sys.argv) > 2 else 0 # Getting DM as an argument or defaults to zero
freqs = fch1 + np.arange(n_channels) * foff # Frequency of each channel
ref_freq = np.max(freqs) # Taking the highest frequency as the reference frequency
delays = 4148.808 * DM * (1.0 / (freqs**2) - 1.0 / (ref_freq**2)) # Delay calculation formula
shifts = np.round(delays / tsamp).astype(int) # Number of samples to shift
max_shift = np.max(shifts)
new_num_time_bins = data.shape[0] - max_shift
dedispersed_data = np.zeros((new_num_time_bins, n_channels), dtype=data.dtype) # Empty array
for ch in range(n_channels):
    s = shifts[ch]
    dedispersed_data[:, ch] = data[s : s + new_num_time_bins, ch] # Shifting each channel according to the delay
######################################################################################################


print("---Plotting Profile---") ######################################################################
# period = 0.7145197
period_start = float(sys.argv[2]) # Getting pulsar period as an argument
period_end = float(sys.argv[3])
periods = np.linspace(period_start, period_end, 1000)
snr1 = []
snr2 = []
for period in periods:
    n_phase_bins = int(period/tsamp) # Calculating suitable number of bins for a single rotation
    if not n_phase_bins:
        n_phase_bins = 1
    d_samples = dedispersed_data.shape[0] # Number samples in the dedispersed data
    times = np.arange(d_samples) * tsamp # Time corresponding to each sample
    phases = (times % period) / period # Phase corresponding to each time
    phase_indices = (phases * n_phase_bins).astype(int) # Alloting each sample to a phase bin
    intensity = np.sum(dedispersed_data, axis=1) # Adding all the frequency channels

    # FIX: Correctly bin the data into a folded profile using np.histogram
    # Weights=intensity gives the sum of intensities in each bin
    profile_sum, bin_edges = np.histogram(phases, bins=n_phase_bins, range=(0.0, 1.0), weights=intensity)
    # Getting the count of samples in each bin to calculate the average
    counts, _ = np.histogram(phases, bins=n_phase_bins, range=(0.0, 1.0))

    # FIX: Safely average all the phase bins to avoid divide-by-zero errors
    profile_avg = np.zeros(n_phase_bins)
    valid_bins = counts > 0
    profile_avg[valid_bins] = profile_sum[valid_bins] / counts[valid_bins]

    ######################################################################################################


    # --- SNR Calculation --- ############################################################################

    # 1. Estimate noise from the raw, long-duration intensity array
    median_intensity = np.median(intensity)
    # Use Median Absolute Deviation (MAD) to calculate noise without bright pulses skewing the result
    mad_intensity = np.median(np.abs(intensity - median_intensity))
    # Multiply by 1.4826 to convert MAD to a standard deviation equivalent (assuming Gaussian noise)
    noise_std_raw = 1.4826 * mad_intensity 

    # 2. Extract the clean signal peak from the folded profile
    # Subtract the baseline median so we only measure the signal height
    signal_peak = np.max(profile_avg) - median_intensity 

    # 3. Calculate Average Single-Pulse SNR 
    # (How loud an average single pulse is compared to the raw time-series noise)
    snr_single_pulse = signal_peak / noise_std_raw

    # 4. Calculate Integrated Profile SNR (Standard Pulsar SNR)
    # (How loud the integrated profile is compared to the off-pulse noise in the folded profile)
    profile_median = np.median(profile_avg)
    mad_profile = np.median(np.abs(profile_avg - profile_median))
    noise_std_profile = 1.4826 * mad_profile
    snr_integrated = (np.max(profile_avg) - profile_median) / noise_std_profile

    snr1.append([float(period), float(snr_single_pulse)])
    snr2.append([float(period), float(snr_integrated)])

    # print(float(period))
    # print(f"Average Single-Pulse SNR: {snr_single_pulse:.2f}")
    # print(f"Integrated Profile SNR:   {snr_integrated:.2f}")

snr1 = np.array(snr1)
snr2 = np.array(snr2)

# 4. FIXING THE PRINTS: Now 2D slicing [:, 1] works perfectly!
print("--- SNR1: Lowest 10 ---")
print(snr1[snr1[:, 1].argsort()][:10])
print("")
print("--- SNR1: Highest 10 ---")
print(snr1[snr1[:, 1].argsort()][-10:])

print("\n\n")

print("--- SNR2: Lowest 10 ---")
print(snr2[snr2[:, 1].argsort()][:10])
print("")
print("--- SNR2: Highest 10 ---")
# Added a missing closing bracket ']' to your original code here
print(snr2[snr2[:, 1].argsort()][-10:]) 
######################################################################################################
