import tifffile as tiff
import os
from imageio import imread, imwrite

rootpath = r'D:\BBNC\Dataset\20251031\noscan\real2_remap'
savepath = r'D:\BBNC\OACC-Net\demo_input2'

tiff_files = [f.replace('.png', '.tif') for f in os.listdir(rootpath) if f.endswith('.png') and not f.endswith('_wigner.png')]
for files in tiff_files:
    imgs = tiff.imread(os.path.join(rootpath, files))
    os.makedirs(os.path.join(savepath, files.replace('.tif', '')), exist_ok=True)
    for i in range(9):
        for j in range(9):
            imwrite(os.path.join(savepath, files.replace('.tif', ''), f'input_Cam{i*9+j:03d}.png'), (imgs[i*9+j, :, :]*255.0).astype('uint8'))