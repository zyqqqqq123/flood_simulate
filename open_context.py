# -*- coding: utf-8 -*-


# #TODO:查看one文件的代码

def open_one(filename,nx,ny):
    import numpy as np
    import matplotlib.pyplot as plt

    # nx, ny = 360, 180
    # nx, ny = 1440, 720
    nx, ny = 4200, 2400
    filename = r'E:\downscale_output\flddph_RP10yr_downscaled.bin'

    a = np.fromfile(filename,dtype=np.float32)
    t = a.size // (ny*nx)

    arr = a.reshape(t,ny,nx)

    # arr[arr > 1e19] = np.nan
    arr[arr < 0] = np.nan
    plt.imshow(arr[0,:,:],cmap='Blues')
    plt.colorbar(label='discharge')
    plt.show()

#TODO:查看某一像元一整年的洪水深度序列的代码

def open_grid():
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # 像元索引。若为 1 基，请各减 1。
    x_idx, y_idx = 2993, 1323
    nx, ny = 4200, 2400
    base = r'E:\flood_mek2'
    year = 1997

    def sanitize(v):
        return np.nan if (v < 0) or (v > 1e19) else float(v)

    dates = pd.date_range(f'{year}-01-01', f'{year}-12-31', freq='D')
    vals = []

    for d in dates:
        fn = os.path.join(base, f'flood_{d:%Y%m%d}.bin')
        if not os.path.exists(fn):
            vals.append(np.nan); continue

        # 只读当前一天
        a = np.fromfile(fn, dtype=np.float32, count=nx*ny)
        if a.size != nx*ny:
            vals.append(np.nan); continue

        # 直接定位该像元，避免保留整年数据
        arr = a.reshape(ny, nx)
        vals.append(sanitize(arr[y_idx, x_idx]))
        # 立即释放大数组引用
        del a, arr
        print(d)

    ts = pd.Series(vals, index=dates, name='flddph_m')

    plt.figure(figsize=(10,3))
    plt.plot(ts.index, ts.values, lw=1)
    plt.ylabel('Flood depth (m)')
    plt.title(f'Pixel ({x_idx}, {y_idx}) daily flood depth in {year}')
    plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()