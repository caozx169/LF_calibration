import tifffile as tiff
import os
from imageio import imread, imwrite

# rootpath = r'D:\BBNC\Dataset\20251031\noscan\real2_remap'
# savepath = r'D:\BBNC\OACC-Net\demo_input2'
rootpath = r'D:\BBNC\Dataset\20251222\real_remap'
savepath = r'D:\Seafile\SeaFile\文档\cvpr2026\SynLF_supp\examples'
tiff_files = ['00085_interp.tif']
# tiff_files = [f.replace('.png', '.tif') for f in os.listdir(rootpath) if f.endswith('.png') and not f.endswith('_wigner.png')]
for files in tiff_files:
    imgs = tiff.imread(os.path.join(rootpath, files))
    os.makedirs(os.path.join(savepath, files.replace('_interp.tif', '')), exist_ok=True)
    for i in range(9):
        for j in range(9):
            imwrite(os.path.join(savepath, files.replace('_interp.tif', ''), f'input_Cam{i*9+j:03d}.jpg'), (imgs[i*9+j, :, :]*255.0).astype('uint8'))