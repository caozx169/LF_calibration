"""Patch obj_aberration.m: add Robust Bisquare to per-view fit."""
with open(r'd:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\obj_aberration.m', 'rb') as f:
    data = f.read()

old = b"            opts = fitoptions('Method', 'NonlinearLeastSquares');\r\n            opts.Display = 'Off';"
new = b"            opts = fitoptions('Method', 'NonlinearLeastSquares');\r\n            opts.Robust = 'Bisquare';\r\n            opts.Display = 'Off';"

count = data.count(old)
print(f'Found {count} occurrences of target')
if count == 1:
    data = data.replace(old, new)
    with open(r'd:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\obj_aberration.m', 'wb') as f:
        f.write(data)
    print('Patched successfully')
else:
    print('Unexpected count, not patching')
