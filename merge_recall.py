import pandas as pd
import glob

# Path to your CSV files
path = '/mnt/data/LLMReconstructionCFG/data/output/*recall.csv' 
all_files = sorted(glob.glob(path))

# Read the first file in its entirety
combined_df = pd.read_csv(all_files[0])

# Loop through the remaining files
for filename in all_files[1:]:
    df = pd.read_csv(filename)
    
    # Drop the first column (index 0) of the current file
    df_no_first_col = df.iloc[:, 1:]
    
    # Concatenate columns side-by-side
    combined_df = pd.concat([combined_df, df_no_first_col], axis=1)

# Save the result
combined_df.to_csv('merged_output.csv', index=False)
