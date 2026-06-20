print("""
Libraries You Need!
    1. your
    2. numpy
    3. cupy (for GPU acceleration)
    4. matplotlib

Usage: python3 script_name.py data_filename.fil period_in_seconds [dispersion_measure_in_(pc cm^-3)]
""")

import sys
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt
from your import Your
import pyqtgraph as pg

# 1. READ DATA (CPU bounds apply here, data must be read from disk first)
filename = str(sys.argv[1])
fil = Your(filename)
print("---Header Information---")
print(fil.your_header)

n_channels = fil.your_header.nchans
n_samples = fil.your_header.nspectra
data_cpu = fil.get_data(nstart=0, nsamp=n_samples)

# Move data to GPU memory
print("Transferring data to GPU...")
data = cp.asarray(data_cpu)

# 2. WINSORIZING / CLIPPING (GPU)
print("---Winsorizing Data---")
top_n_percent = 1.5
bottom_n_percent = 1.0

upper_limit = cp.percentile(data, 100 - top_n_percent)
lower_limit = cp.percentile(data, bottom_n_percent)
data = cp.clip(data, lower_limit, upper_limit)

# 3. CORRECTING FOR DISPERSION MEASURE (GPU)
print("---Dedispersing Data---")
fch1 = fil.your_header.fch1
foff = fil.your_header.foff
tsamp = fil.your_header.tsamp
DM = float(sys.argv[3]) if len(sys.argv) > 2 else 0

freqs = fch1 + cp.arange(n_channels) * foff
ref_freq = cp.max(freqs)

delays = 4148.808 * DM * (1.0 / (freqs**2) - 1.0 / (ref_freq**2))
shifts = cp.round(delays / tsamp).astype(int)
max_shift = int(cp.max(shifts))
new_num_time_bins = data.shape[0] - max_shift

dedispersed_data = cp.zeros((new_num_time_bins, n_channels), dtype=data.dtype)

# Slicing is highly efficient in CuPy
for ch in range(n_channels):
    s = int(shifts[ch])
    dedispersed_data[:, ch] = data[s : s + new_num_time_bins, ch]

# 4. PULSE PROFILE FOLDING (GPU - Vectorized)
print("---Calculating Profile---")
period = float(sys.argv[2])
n_phase_bins = int(period / tsamp)
d_samples = dedispersed_data.shape[0]

# Vectorized phase calculation
times = cp.arange(d_samples) * tsamp 
phases = (times % period) / period
phase_indices = (phases * n_phase_bins).astype(int)

# Collapse frequency channels
intensity = cp.sum(dedispersed_data, axis=1)

# Vectorized folding using bincount instead of a slow Python for-loop
profile = cp.bincount(phase_indices, weights=intensity, minlength=n_phase_bins)
counts = cp.bincount(phase_indices, minlength=n_phase_bins)
profile /= cp.maximum(counts, 1) # Prevent division by zero just in case

# Move processed data back to CPU for Matplotlib
print("Transferring data back to CPU for plotting...")
dedispersed_data_cpu = dedispersed_data.get()
profile_cpu = profile.get()
freqs_cpu = freqs.get()

print("---Launching Interactive Viewer---")

# Create the application and main window
app = pg.mkQApp("Pulsar Viewer")
win = pg.GraphicsLayoutWidget(show=True, title="Pulsar Dynamic Spectra")
win.resize(1000, 600)

# Add a plot area
plot = win.addPlot(title="Interactive Waterfall Plot")
plot.setLabel('bottom', "Time Bin")
plot.setLabel('left', "Frequency Channel")

# LOCK Y-AXIS INTERACTIVITY: Mouse dragging/zooming only affects X
plot.setMouseEnabled(x=True, y=False)

# Create an ImageItem and add it to the plot
# PyQtGraph expects data in (x, y) format, so a (time, frequency) array works perfectly natively
img = pg.ImageItem(dedispersed_data_cpu)
plot.addItem(img)

# Optional: Add a viridis-like colormap
colormap = pg.colormap.get('viridis')
img.setColorMap(colormap)

# Start the Qt event loop (this pauses the script until you close the window)
pg.exec()

# # 5. PLOTTING (CPU)
# print("---Plotting Waterfall---")
# plt.figure(figsize=(10, 6))
# plt.imshow(dedispersed_data_cpu.T, aspect="auto", origin="lower", 
#            extent=(0, dedispersed_data_cpu.shape[0]*tsamp, freqs_cpu.min(), freqs_cpu.max()), 
#            cmap="viridis")
# plt.colorbar(label="Intensity")
# plt.xlabel('Time (s)')
# plt.ylabel('Frequency (MHz)')
# plt.title("Dynamic Spectra")
# plt.tight_layout()
# output_filename = "dynamic_spectra_" + filename + ".png"
# plt.savefig(output_filename, dpi=600)
# print(f"Saved: {output_filename}")
# plt.close()
#
# print("---Plotting Zoomed Waterfall---")
# start_samp = int(dedispersed_data_cpu.shape[0] * 0.49)
# end_samp = int(dedispersed_data_cpu.shape[0] * 0.51)
#
# plt.figure(figsize=(10, 6))
# plt.imshow(dedispersed_data_cpu[start_samp:end_samp].T, aspect="auto", origin="lower", 
#            extent=(start_samp*tsamp, end_samp*tsamp, freqs_cpu.min(), freqs_cpu.max()), 
#            cmap="viridis")
# plt.colorbar(label="Intensity")
# plt.xlabel('Time (s)')
# plt.ylabel('Frequency (MHz)')
# plt.title("Dynamic Spectra zoomed at middle 2%")
# plt.tight_layout()
# output_filename = "dynamic_spectra_zoomed_" + filename + ".png"
# plt.savefig(output_filename, dpi=600)
# print(f"Saved: {output_filename}")
# plt.close()
#
# print("---Plotting Profile---")
# plt.figure(figsize=(10, 6))
# plt.plot(np.linspace(0, 1, n_phase_bins), profile_cpu)
# plt.xlabel("Phase")
# plt.ylabel("Intensity")
# plt.title("Pulse Profile")
# plt.tight_layout()
# output_filename = "profile_" + filename + '.png'
# plt.savefig(output_filename, dpi=600)
# print(f"Saved: {output_filename}")
# plt.close()
