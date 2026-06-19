print("""
Libraries You Need!
    1.Your
    2.Numpy
    3.Matplotlib

Usage: python3 script_name.py data_filename.fil period_in_seconds [dispersion_measure_in_(pc cm^-3)]

       [] meaning optional
""")



# If saving plots leading any error, try uncommenting below two lines.
# import matplotlib
# matplotlib.use("Agg")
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
# DM = 26.76 # Dispersion Measure
DM = float(sys.argv[3]) if len(sys.argv) > 2 else 0 # Getting DM as an argument or defaults to zero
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



print("---Plotting Waterfall---") ####################################################################
plt.figure(figsize=(10, 6))
# dynamic_spectra = plt.pcolormesh([i*tsamp for i in range(dedispersed_data.shape[0])], freqs[::-1], dedispersed_data.T, cmap="viridis", shading="nearest")
# cbar = plt.colorbar(dynamic_spectra, label="Intensity")
plt.imshow(dedispersed_data.T, aspect="auto", origin="lower", extent=(float(0), float(dedispersed_data.shape[0]*tsamp), float(freqs.min()), float(freqs.max())), cmap="viridis")
plt.colorbar(label="Intensity")
plt.xlabel('Time (s)')
plt.ylabel('Frequency (MHz)')
plt.title("Dynamic Spectra")
plt.tight_layout()
output_filename = "dynamic_spectra_" + filename + ".png"
plt.savefig(output_filename, dpi=600)
print(f"The dynamic spectra is saved as \"{output_filename}\".")
# plt.show()
plt.close()
######################################################################################################



print("---Plotting Zoomed Waterfall---") #############################################################
# Start and end sample indices corresponding to the middle 2% of the dedispersed data
start_samp = int(dedispersed_data.shape[0] * 0.49)
end_samp = int(dedispersed_data.shape[0] * 0.51)
plt.figure(figsize=(10, 6))
plt.imshow(dedispersed_data[start_samp:end_samp].T, aspect="auto", origin="lower", extent=(float(start_samp*tsamp), float(end_samp*tsamp), float(freqs.min()), float(freqs.max())), cmap="viridis")
plt.colorbar(label="Intensity")
plt.xlabel('Time (s)')
plt.ylabel('Frequency (MHz)')
plt.title("Dynamic Spectra zoomed at middle 2%")
plt.tight_layout()
output_filename = "dynamic_spectra_zoomed_" + filename + ".png"
plt.savefig(output_filename, dpi=600)
print(f"The zoomed dynamic spectra is saved as \"{output_filename}\".")
# plt.show()
plt.close()
######################################################################################################



print("---Plotting Profile---") ######################################################################
# period = 0.7145197
period = float(sys.argv[2]) # Getting pulsar period as an argument
n_phase_bins = int(period/tsamp) # Calculating suitable number of bins for a single rotation
d_samples = dedispersed_data.shape[0] # Number samples in the dedispersed data
times = np.arange(n_samples) * tsamp # Time corresponding to each sample
phases = (times % period) / period # Phase corresponding to each time
phase_indices = (phases * n_phase_bins).astype(int) # Alloting each sample to a phase bin
intensity = np.sum(dedispersed_data, axis=1) # Adding all the frequency channels

profile = np.zeros(n_phase_bins)
counts = np.zeros(n_phase_bins)
# Adding all the samples in a bin for all the phase bins
for t in range(d_samples):
    p = phase_indices[t]
    profile[p] += intensity[t]
    counts[p] += 1
profile /= counts # Averaging all the phase bins

plt.figure(figsize=(10, 6))
plt.plot(np.linspace(0, 1, n_phase_bins), profile)
plt.xlabel("Phase")
plt.ylabel("Intensity")
plt.title("Pulse Profile")
plt.tight_layout()
output_filename = "profile_" + filename + '.png'
plt.savefig(output_filename, dpi=600)
print(f"The profile is saved as \"{output_filename}\".")
# plt.show()
plt.close()
######################################################################################################
