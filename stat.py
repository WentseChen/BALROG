import os
import json
import numpy as np
import matplotlib.pyplot as plt

# Specify the directory where your JSON files are located
# for task in ["goto", "pickup", "pick_up_seq_go_to", "open"]:
task = "goto"
folder_path = f'/u/wchen11/BALROG/results/2025-05-26_01-54-36_cot_meta-llama_Llama-3.2-3B-Instruct/babyai/BabyAI-MixedTrainLocal-v0/{task}/BabyAI-MixedTrainLocal-v0'
# Iterate over all files in the directory
succ = []
for filename in os.listdir(folder_path):
    if filename.endswith('.json'):
        file_path = os.path.join(folder_path, filename)
        with open(file_path, 'r') as file:
            try:
                # Load JSON data from the file
                json_data = json.load(file)
                # Print or process the JSON data as needed
                succ.append(float(json_data["num_steps"]))
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON from {filename}: {e}")
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    
max_turns = int(np.ceil(np.max(succ)))
bin_edges = np.arange(0, max_turns + 16, 16)

# Compute histogram
counts, _ = np.histogram(succ, bins=bin_edges)
counts = counts.astype(float)  # convert to float before division
counts /= np.sum(counts)

# Define bin labels for x-axis
bin_labels = [f"{i+1}-{i+16}" for i in bin_edges[:-1]]

# Plot


plt.figure(figsize=(6.5, 5))
plt.bar(bin_labels, counts, color='#468de4')
plt.ylabel('Frequency', fontsize=25)
plt.xlabel('Number of Turns per Trajectory', fontsize=25)
plt.xticks(rotation=0, fontsize=25)
plt.yticks(fontsize=25)
plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('freq.png')
plt.savefig('freq.pdf')