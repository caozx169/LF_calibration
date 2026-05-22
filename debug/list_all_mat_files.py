import glob
import os

search_pattern = "D:/BBNC/Dataset/**/*.mat"
mat_files = glob.glob(search_pattern, recursive=True)
print("Found MAT files:")
for f in mat_files:
    size_kb = os.path.getsize(f) / 1024
    print(f"  {f} ({size_kb:.2f} KB)")
