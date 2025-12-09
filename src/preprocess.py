import numpy as np
from Bio import SeqIO
import matplotlib.pyplot as plt
import os

# Amino acid to numeric encoding
amino_acids = 'ARNDCQEGHILKMFPSTWYV'  # Standard amino acids
aa_to_index = {aa: i+1 for i, aa in enumerate(amino_acids)}  # Map amino acids to numbers

# Function to convert a sequence to a 2D matrix
def sequence_to_matrix(sequence, size=224):
    matrix = np.zeros((size, size))
    seq_length = len(sequence)
    for i in range(min(seq_length, size)):
        for j in range(min(seq_length, size)):
            aa_i = sequence[i] if sequence[i] in aa_to_index else 'A'
            aa_j = sequence[j] if sequence[j] in aa_to_index else 'A'
            matrix[i][j] = (aa_to_index[aa_i] + aa_to_index[aa_j]) / 2  # Simple encoding
    return matrix

# Process the FASTA file and save images
input_file = "data/seqdump-2.txt"
output_dir = "images"
os.makedirs(output_dir, exist_ok=True)

print("Processing sequences...")
for record in SeqIO.parse(input_file, "fasta"):
    seq = str(record.seq).replace('-', '')  # Remove gaps
    matrix = sequence_to_matrix(seq)

    # Save matrix as an image
    plt.imshow(matrix, cmap="viridis")
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, f"{record.id}.png"), bbox_inches='tight', pad_inches=0)
    plt.close()

print(f"Processing complete. Images saved in {output_dir}.")
