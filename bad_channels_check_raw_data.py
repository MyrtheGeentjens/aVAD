
import mne
import os
import numpy as np
import matplotlib.pyplot as plt
import mplcursors




   
#FUNCTIONS

def plot_mean_PSD_all_channels(psd_data):

    avg_per_channel = psd_data.mean(axis=1) #shape (n_channels,) --> mean per channel
    
    mean= np.mean(avg_per_channel)
    std= np.std(avg_per_channel)

    plt.plot(avg_per_channel, marker='o')

    plt.axhline(y=mean, linestyle='--', color='red', label='mean')
    plt.axhline(y=mean+3*std, linestyle='solid', label='mean + 3*std')
    plt.axhline(y=mean-3*std, linestyle='solid', label='mean -3*std')

    plt.xlabel("Channel")
    plt.ylabel("Average PSD")
    plt.title("Avg PSD per channel")
    plt.legend() 
    plt.show()


    #indicate bad channels
    bads=[]
    for avg in avg_per_channel:
        if avg > mean + 3*std or avg < mean - 3*std:
            bad=1
        else:
            bad=0
        bads.append(bad)

    bads_list = []

    for ch_name, bad in zip(raw_lab.info['ch_names'], bads):
        if bad == 1:
            bads_list.append(ch_name)

    print("bad channels:", bads_list)


def top_10_PSD_value(psd_data, frequency, freq_bins, ch_names):

    #change to dB
    psd_data_db = psd_data

    # Find closest frequency index
    idx = np.argmin(np.abs(freq_bins - frequency))
    actual_freq = freq_bins[idx]

    # PSD values at that frequency
    psd_at_freq = psd_data_db[:, idx]

    # Get indices of top 10 channels
    top5_idx = np.argsort(psd_at_freq)[-10:][::-1]

    print(f"\nTop 10 channels at ~{actual_freq:.2f} Hz:\n")

    for rank, i in enumerate(top5_idx, start=1):
        print(f"{rank}. Kanaal {i} ({ch_names[i]}) -> PSD: {psd_at_freq[i]:.6e}")

import numpy as np
import matplotlib.pyplot as plt

def boxplot_psd_at_freq(psd_data, frequency, freq_bins, ch_names=None):
    """
    Maakt een boxplot van alle PSD-waarden bij een bepaalde frequentie (bv. 50 Hz).

    Parameters:
    - psd_data: array (n_channels x n_freqs)
    - frequency: gewenste frequentie (bv. 50)
    - freq_bins: array met frequenties
    - ch_names: optioneel, lijst met kanaalnamen
    """

    # Zoek dichtstbijzijnde frequentie-index
    idx = np.argmin(np.abs(freq_bins - frequency))
    actual_freq = freq_bins[idx]

    # PSD waarden op die frequentie
    psd_at_freq = psd_data[:, idx]

    # Boxplot maken
    plt.figure(figsize=(6, 6))
    plt.boxplot(psd_at_freq, vert=True)

    plt.title(f"Boxplot PSD waarden bij ~{actual_freq:.2f} Hz")
    plt.ylabel("PSD")
    plt.xticks([1], [f"{actual_freq:.2f} Hz"])

    plt.grid(True)
    plt.show()

def plot_psd(psd):
    
    psd.plot(average=False, show= True )
    plt.show()

def plot_hoover_psd(psd, ch_names):

    fig = psd.plot(average=False, show=False)
   
    axes = fig.axes

    lines = []
    for ax in axes:
        lines.extend(ax.get_lines())

    # Only keep the first N lines that match the number of channels
    # (other lines might be grid, borders, etc.)
    n_ch = len(ch_names)
    lines = lines[:n_ch]

    if len(lines) != n_ch:
        print(f"Warning: found {len(lines)} lines but expected {n_ch} channels")

    # Map each line to its channel
    line_to_channel = dict(zip(lines, ch_names))

    # Add hover
    cursor = mplcursors.cursor(lines, hover=True)

    @cursor.connect("add")
    def on_add(sel):
        line = sel.artist
        ch_name = line_to_channel.get(line, "Unknown")

        x, y = sel.target
        sel.annotation.set_text(f"{ch_name}\nFreq: {x:.1f} Hz\nPSD: {y:.2f}")

    plt.show()

 #----TOOLS TO LOOK FOR THE OUTLIERS----

 ## inputs ##
subj_ids= [23]
video=2
subjects = ['Pilot_1', 'Pilot_2', 'Pilot_3', 'Pilot_4', 'Pilot_5', 'Pilot_6', 'Pilot_7','Pilot_8', 'Main_9', 'Main_10', 'Main_11', 'Main_12', 'Main_13', 'Main_14', 'Main_15', 'Main_16', 'Main_17', 'Main_18', 'Main_19', 'Main_20', 'Main_21', 'Main_22', 'Main_23']
data_folders = [rf"C:\Users\Myrth\Documents\Recordings\{subj}" for subj in subjects]

#load one video per subject
one_video_per_subject= []
for i in range(len(subjects)):
    subject=subjects[i]
    print(subject)
    all_files_eeg = [f for f in os.listdir(data_folders[i]) if f.endswith('.set')]
    video_path = os.path.join(data_folders[i], all_files_eeg[video])
    one_video_per_subject.append(video_path)

#only look at the chosen paths
for subj_id in subj_ids:
    video_path= one_video_per_subject[subj_id-1]
    
    print("processing subject", subj_id, "...")

    # Load the .set file (requires the .fdt file in the same folder)
    raw_lab = mne.io.read_raw_eeglab(video_path, preload=True)

    # Rename channels and set montages
    biosemi_layout = mne.channels.read_layout('biosemi')
    ch_names_map = dict(zip(raw_lab.info['ch_names'], biosemi_layout.names)) #also 4 EOG channels included
    raw_lab.rename_channels(ch_names_map)
    montage = mne.channels.make_standard_montage('biosemi64')
    raw_lab.set_montage(montage)
    ch_names = raw_lab.info['ch_names'][:64] #only keep EEG
   

    

    #compute average and std
    psd = raw_lab.compute_psd(fmax=60)  #by default only takes EEG channels and no EOG
    psd_data = psd.get_data() # shape: (n_channels, n_freqs) / (64,61)
    
    freq_bins= psd.freqs
    ch_names=psd.ch_names

    psd_cropped = psd.get_data()[:, 45:55] # shape: (n_channels, n_freqs)

    

    plot_mean_PSD_all_channels(psd_data)
    top_10_PSD_value(psd_data, 50, freq_bins, ch_names)
    plot_hoover_psd(psd, ch_names)
    boxplot_psd_at_freq(psd_data, 50, freq_bins, ch_names=None)
    
    psd.plot(average=False, show= True, picks= ['POz', 'P2', 'PO4', 'O2', 'P4'] )
    plt.show()






