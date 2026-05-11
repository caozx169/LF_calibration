import tifffile as tiff
import os
from imageio import imread, imwrite

rootpath = r'D:\BBNC\Dataset\20251222\real_remap'
savepath = r'C:\Users\Admin\Downloads\tmpdata\rgbd'
tiff_files = [f.replace('.png', '.tif') for f in os.listdir(rootpath) if f.endswith('_interp.tif')]
for files in tiff_files:
    imgs = tiff.imread(os.path.join(rootpath, files))
    centerviews = imgs[imgs.shape[0]//2]
    depth = tiff.imread(os.path.join(rootpath, files.replace('_interp.tif', '_z_proj.tif')))
    imwrite(os.path.join(savepath, files.replace('_interp.tif', '_rgb.png')), (centerviews*255.0).astype('uint8'))
    tiff.imwrite(os.path.join(savepath, files.replace('_interp.tif', '_depth.tif')), depth)
    

# 我是根据tif2hci.py修改的，主要是把中心视图和深度图分别保存了，中心视图保存为png格式，深度图保存为tif格式。
# i am sb