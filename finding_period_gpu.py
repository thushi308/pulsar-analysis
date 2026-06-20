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
import pyqtgraph.exporters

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
DM = float(sys.argv[5]) if len(sys.argv) > 4 else 0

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
period_start = float(sys.argv[2])
period_end = float(sys.argv[3])
n_points = int(sys.argv[4])
periods = np.linspace(period_start, period_end, n_points)

# average_snr = cp.zeros(len(periods))
# integrated_snr = cp.zeros(len(periods))

average_snr_cpu = np.zeros(len(periods))
integrated_snr_cpu = np.zeros(len(periods))

d_samples = dedispersed_data.shape[0]
times = cp.arange(d_samples) * tsamp
intensity = cp.sum(dedispersed_data, axis=1)

intensity_median = cp.median(intensity)
intensity_mad = cp.median(cp.abs(intensity - intensity_median))
intensity_noise_std = 1.4826 * intensity_mad

# def calculate_snr(signal, data):
#     median = cp.median(data)
#     mad = cp.median(cp.abs(data - median))
#     noise_std = 1.4826 * mad
#     signal_peak = cp.max(signal) - median
#     snr = signal_peak / noise_std
#     return snr

for i in range(len(periods)):
    period = periods[i]
    n_phase_bins = int(period / tsamp)
    

    # Vectorized phase calculation
     
    phases = (times % period) / period
    phase_indices = (phases * n_phase_bins).astype(int)

    # Collapse frequency channels
    

    # Vectorized folding using bincount instead of a slow Python for-loop
    profile = cp.bincount(phase_indices, weights=intensity, minlength=n_phase_bins)
    counts = cp.bincount(phase_indices, minlength=n_phase_bins)
    profile /= cp.maximum(counts, 1) # Prevent division by zero just in case

    signal_peak_avg = cp.max(profile) - intensity_median
    avg_snr = signal_peak_avg / intensity_noise_std
    average_snr_cpu[i] = float(avg_snr) # Store directly to CPU array

    # --- Calculate Integrated SNR ---
    # Compare folded profile peak to the folded profile background noise
    prof_median = cp.median(profile)
    prof_mad = cp.median(cp.abs(profile - prof_median))
    
    # Prevent division by zero if the profile is perfectly flat
    if prof_mad == 0:
        integrated_snr_cpu[i] = 0.0
    else:
        prof_noise_std = 1.4826 * prof_mad
        signal_peak_int = cp.max(profile) - prof_median
        int_snr = signal_peak_int / prof_noise_std
        integrated_snr_cpu[i] = float(int_snr)

print(average_snr_cpu)
print(integrated_snr_cpu)

print("---Plotting and Saving Periodogram---")

# 1. Create the application and main window
app = pg.mkQApp("Period Search Viewer")
win = pg.GraphicsLayoutWidget(show=True, title="Pulsar Period Search")
win.resize(1000, 600)

# 2. Add a plot area to the window
plot = win.addPlot(title="Periodogram (SNR vs. Trial Period)")
plot.setLabel('bottom', "Trial Period (s)")
plot.setLabel('left', "Signal-to-Noise Ratio (SNR)")
plot.addLegend()

plot.setMouseEnabled(x=True, y=False)

# 3. Plot the data natively in PyQtGraph
# We use pens to color the lines natively
plot.plot(periods, average_snr_cpu, pen=pg.mkPen('cyan', width=2), name="Average SNR")
plot.plot(periods, integrated_snr_cpu, pen=pg.mkPen('yellow', width=2), name="Integrated SNR")

# 4. Force Qt to process the drawing events immediately so it renders before saving
app.processEvents()

# 5. Export the rendered scene directly to a PNG
exporter = pg.exporters.ImageExporter(win.scene())
output_filename = "periodogram_" + filename + ".png"
exporter.export(output_filename)
print(f"The periodogram was successfully saved to \"{output_filename}\".")

# 6. Launch the interactive window
# The script will pause here until you manually close the PyQtGraph window
pg.exec()

# # Move processed data back to CPU for Matplotlib
# print("Transferring data back to CPU for plotting...")
# dedispersed_data_cpu = dedispersed_data.get()
# profile_cpu = profile.get()
# freqs_cpu = freqs.get()
#
# print("---Launching Interactive Viewer---")
#
# # Create the application and main window
# app = pg.mkQApp("Pulsar Viewer")
# win = pg.GraphicsLayoutWidget(show=True, title="Pulsar Dynamic Spectra")
# win.resize(1000, 600)
#
# # Add a plot area
# plot = win.addPlot(title="Interactive Waterfall Plot")
# plot.setLabel('bottom', "Time Bin")
# plot.setLabel('left', "Frequency Channel")
#
# # LOCK Y-AXIS INTERACTIVITY: Mouse dragging/zooming only affects X
# plot.setMouseEnabled(x=True, y=False)
#
# # Create an ImageItem and add it to the plot
# # PyQtGraph expects data in (x, y) format, so a (time, frequency) array works perfectly natively
# img = pg.ImageItem(dedispersed_data_cpu)
# plot.addItem(img)
#
# # Optional: Add a viridis-like colormap
# colormap = pg.colormap.get('viridis')
# img.setColorMap(colormap)
#
# # Start the Qt event loop (this pauses the script until you close the window)
# pg.exec()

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
