# -*- coding: utf-8 -*-


# TODO:裁剪one文件的代码


def clip_one():
    import numpy as np, os, glob


    IN_DIR  = r"E:\test_1deg\runoff"          # 源目录
    OUT_DIR = r"E:\test_1deg\runoff_1deg_CHN"      # 目标目录
    PATTERN = "Roff____*.one"            # 文件名模式（保持同名输出）

    # ==== 网格与字节序（全球1°：180×360；float32）====
    NY, NX  = 180, 360
    DTYPE   = "<f4"   # 小端float32；若读出异常可试 ">f4"

    # ==== 坐标设置 ====
    LON_MODE  = "-180_180"   # 你的经度是 -180..180 还是 0..360
    LAT_ORDER = "NtoS"       # 纬度存储为 北→南(NtoS) 或 南→北(StoN)

    # ==== 裁剪范围（中国）====
    LON_W, LON_E = 70, 140   # degE
    LAT_S, LAT_N = 15, 55    # degN

    # ---- 索引换算 ----
    def lon_to_col(lon):
        return int(round(lon + 180)) if LON_MODE=="-180_180" else int(round(lon % 360))
    def lat_to_row(lat):
        return int(round(90 - lat)) if LAT_ORDER=="NtoS" else int(round(lat + 90))

    c0, c1 = lon_to_col(LON_W), lon_to_col(LON_E) + 1  # 右边界+1 便于切片
    r0, r1 = lat_to_row(LAT_N), lat_to_row(LAT_S) + 1
    assert 0 <= r0 < r1 <= NY and 0 <= c0 < c1 <= NX, "裁剪范围越界"

    os.makedirs(OUT_DIR, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(IN_DIR, PATTERN)))
    if not paths:
        raise SystemExit("未找到待裁剪文件")

    exp_size = NY * NX
    for p in paths:
        a = np.fromfile(p, dtype=DTYPE)
        if a.size != exp_size:
            print(f"[跳过] 尺寸不符: {os.path.basename(p)} got {a.size}, expect {exp_size}")
            continue
        a = a.reshape(NY, NX)
        sub = a[r0:r1, c0:c1]
        out = os.path.join(OUT_DIR, os.path.basename(p))
        sub.astype("<f4").tofile(out)  # 统一写小端float32
        print(f"[OK] {os.path.basename(p)} -> {sub.shape} 保存到 {out}")


#TODO:one文件转为nc的代码

def one2nc():
    import numpy as np
    import xarray as xr
    from pathlib import Path

    # 参数
    fname = r"E:\risk_result\his_daily_runoff_one\Roff____20000101.one"
    out_nc = r"E:\test_1deg\test____20000101_china.nc"
    dtype = np.float32
    LON_W, LON_E = -180, 180
    LAT_S, LAT_N = -90, 90
    res = 1.0

    nx = int((LON_E - LON_W) / res)   # 70
    ny = int((LAT_N - LAT_S) / res)   # 40
    lon = np.arange(LON_W + res/2, LON_E, res, dtype=np.float32)                 # 70.5..139.5
    lat = np.arange(LAT_N - res/2, LAT_S - res/2, -res, dtype=np.float32)        # 54.5..15.5  北->南

    # 读取与重塑
    N = nx * ny
    buf = np.fromfile(fname, dtype=dtype)
    assert buf.size == N, f"大小不符: 读到 {buf.size} 元素，应为 {N}"
    data = buf.reshape(ny, nx)  # 假定纬度北->南，行对应纬度，列对应经度

    # 如发现地图上下颠倒，取消下一行注释：
    # data = data[::-1, :]

    # 写 nc
    ds = xr.Dataset(
        {"runoff": (["lat", "lon"], data, {"units": "kg m-2 s-1"})},
        coords={
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={"title": "Runoff (from .one)", "grid": "1deg China 70-140E,15-55N"},
    )
    encoding = {"runoff": {"dtype": "float32", "zlib": True, "complevel": 4}}
    ds.to_netcdf(out_nc, encoding=encoding)
    print("Saved:", out_nc)

#TODO: tif转One的代码



def global_transform(xmin, ymax, resx, resy):
    return Affine(resx, 0.0, xmin, 0.0, resy, ymax)

def rowcol_from_xy(transform: Affine, x, y):
    inv = ~transform
    c, r = inv * (x, y)
    if not (abs(c - round(c)) < 1e-6 and abs(r - round(r)) < 1e-6):
        raise ValueError(f"坐标不严格落在网格节点：col={c}, row={r}")
    return int(round(r)), int(round(c))

def quick_stats(name, a):
    finite = np.isfinite(a)
    mn = np.nanmin(a[finite]) if finite.any() else np.nan
    mx = np.nanmax(a[finite]) if finite.any() else np.nan
    print(f"{name}: min={mn}, max={mx}, finite_cnt={int(finite.sum())}, total={a.size}")

def plausible(arr):
    finite = np.isfinite(arr)
    if finite.sum() < 0.95 * arr.size:
        return False
    mx = np.nanmax(np.abs(arr[finite]))
    if mx > 1e10:
        return False
    vals, cnts = np.unique(arr[finite][:min(200000, finite.sum())], return_counts=True)
    if cnts.max() > 0.99 * finite.sum():
        return False
    return True

def infer_dtype_endian(path, nrows, ncols):
    size_bytes = os.path.getsize(path); n = nrows * ncols
    candidates_by_bpp = [dtype for bpp, dtype in [(4,'float32'),(8,'float64'),(2,'int16'),(4,'int32')]
                         if size_bytes == n * bpp] or ['float32','float64','int32','int16']
    tried = []
    for dtype in candidates_by_bpp:
        for endian in ('>','<'):
            dt = np.dtype(dtype).newbyteorder(endian)
            arr = np.fromfile(path, dtype=dt, count=n)
            if arr.size != n: continue
            arr = arr.reshape((nrows, ncols))
            if plausible(arr.astype('float64', copy=False)):
                return dt, arr
            arr_sw = arr.byteswap().newbyteorder()
            if plausible(arr_sw.astype('float64', copy=False)):
                dt_sw = np.dtype(dtype).newbyteorder('<' if endian=='>' else '>')
                return dt_sw, arr_sw
            tried.append((dtype, endian, 'bad'))
    print("警告：未能可靠识别 .one 类型/端序，回退 float32 大端。"); print("尝试结果：", tried)
    dt = np.dtype('float32').newbyteorder('>')
    arr = np.fromfile(path, dtype=dt, count=n).reshape((nrows, ncols))
    return dt, arr

def out_name_from_template(template_path, date_str, out_dir):
    base = os.path.basename(template_path)
    new = re.sub(r'\d{8}', date_str, base)
    if new == base:
        new = f"{date_str}.one"
    return os.path.join(out_dir, new)

def tif2one():
    # -*- coding: utf-8 -*-
    import os, re
    import numpy as np
    import rasterio
    from rasterio.transform import Affine

    # ===================== 配置区 =====================
    # 模板 .one（仅用于形状/端序/初值）
    ONE_IN = r"E:\test_1deg\runoff\Roff____20000101.one"
    OUT_DIR = r"E:\risk_result\his_daily_runoff_one_1109"  # 批量输出文件夹
    TIF_DIR = r"E:\risk_result\his_daily_runoff_resam"  # 含 *_filled.tif 的文件夹

    NROWS, NCOLS = 180, 360
    X_MIN, Y_MAX = -180.0, 90.0
    RES_X = 360.0 / NCOLS
    RES_Y = -180.0 / NROWS

    # 业务规则
    SET_NEG_TO_ZERO = True  # ← 新增：将小于0的像元置0
    UNIT_TO_MM = True  # ← 如需 m/day→mm/day 转换
    RESPECT_TIF_NODATA = True
    # =================== 配置结束 ===================

    os.makedirs(OUT_DIR, exist_ok=True)

    # 读模板 .one
    dt, base_glb = infer_dtype_endian(ONE_IN, NROWS, NCOLS)
    quick_stats("TEMPLATE_ONE", base_glb)

    # 全局仿射
    G = global_transform(X_MIN, Y_MAX, RES_X, RES_Y)

    # 扫描 TIF_DIR
    tif_files = sorted([f for f in os.listdir(TIF_DIR) if re.match(r'^\d{8}_filled\.tif$', f)])
    if not tif_files:
        raise FileNotFoundError("未找到形如 20000101_filled.tif 的文件")

    for fname in tif_files:
        date_str = fname[:8]
        tif_path = os.path.join(TIF_DIR, fname)

        # 读 tif
        with rasterio.open(tif_path) as ds:
            chn = ds.read(1).astype(np.float32)
            tr = ds.transform
            nodata = ds.nodata
            bounds = ds.bounds
            h, w = chn.shape
            if not np.isclose(tr.a, RES_X) or not np.isclose(tr.e, RES_Y):
                raise ValueError(f"{fname} 分辨率不一致：tif({tr.a},{tr.e}) vs one({RES_X},{RES_Y})")

        # 定位切片
        row0, col0 = rowcol_from_xy(G, bounds.left, bounds.top)
        if row0 < 0 or col0 < 0 or row0 + h > NROWS or col0 + w > NCOLS:
            raise IndexError(f"{fname} 切片越界：row0={row0}, col0={col0}, h={h}, w={w}")

        # ===== 有效掩膜（不依赖数值正负）=====
        valid = np.isfinite(chn)
        if RESPECT_TIF_NODATA and nodata is not None:
            valid &= (chn != nodata) if not np.isnan(nodata) else ~np.isnan(chn)
        suspect = (chn >= 9.9e19) | (chn <= -3.0e38) | (np.abs(chn) >= 3.3e38) | (chn <= -9999)
        valid &= ~suspect

        # ===== 先把负值置 0（仅对有效像元）=====
        chn_fixed = chn.copy()
        if SET_NEG_TO_ZERO:
            neg_mask = valid & (chn_fixed < 0)
            chn_fixed[neg_mask] = 0.0

        # ===== 单位转换（可选）=====
        if UNIT_TO_MM:
            chn_fixed[valid] *= 1000.0  # 例如 m/day → mm/day

        # ===== 写入到模板网格 =====
        glb = base_glb.copy()
        # 注意：这里用 valid 掩膜，确保“由负到 0”的修改能写回
        glb[row0:row0 + h, col0:col0 + w][valid] = chn_fixed[valid]

        out_one = out_name_from_template(ONE_IN, date_str, OUT_DIR)
        glb.astype(dt, copy=False).tofile(out_one)
        print(f"写出：{out_one}  覆盖像元数：{int(valid.sum())}")

    print(f"完成：{len(tif_files)} 个 TIF → .one")

# #TODO:nc转为tif的代码






def nc_daily_to_tif(nc_path, out_dir, varname, user_nodata=None, filename_fmt="{date}.tif"):
    """
    仅输出指定年份(默认2000)的逐日 GeoTIFF。
    """
    os.makedirs(out_dir, exist_ok=True)
    ds = Dataset(nc_path, 'r')

    lat_name = 'latitude' if 'latitude' in ds.variables else 'lat'
    lon_name = 'longitude' if 'longitude' in ds.variables else 'lon'
    lat = np.array(ds.variables[lat_name][:], dtype=np.float64)
    lon = np.array(ds.variables[lon_name][:], dtype=np.float64)

    if 'time' not in ds.variables:
        raise ValueError("未找到 'time' 维度")
    time_var = ds.variables['time']
    dates = num2date(time_var[:], units=time_var.units,
                     calendar=getattr(time_var, 'calendar', 'standard'))

    v = ds.variables[varname]
    dims = v.dimensions
    if dims == ('time', lat_name, lon_name):
        layout = 'txy'
    elif dims == (lat_name, lon_name, 'time'):
        layout = 'xyt'
    else:
        raise ValueError(f"不支持的维度顺序: {dims}")

    nodata = user_nodata
    if nodata is None:
        nodata = getattr(v, '_FillValue', None)
    if nodata is None:
        nodata = getattr(v, 'missing_value', None)

    lon_asc = lon[0] <= lon[-1]
    lat_asc = lat[0] <= lat[-1]

    lon_min, lon_max = (lon.min(), lon.max())
    lat_min, lat_max = (lat.min(), lat.max())
    nlon, nlat = lon.size, lat.size
    dx = (lon_max - lon_min) / (nlon - 1) if nlon > 1 else 0.0
    dy = (lat_max - lat_min) / (nlat - 1) if nlat > 1 else 0.0

    geotransform = (lon_min, dx, 0.0, lat_max, 0.0, -abs(dy) if dy != 0 else -1e-9)

    srs = osr.SpatialReference(); srs.ImportFromEPSG(4326)
    wkt = srs.ExportToWkt()
    driver = gdal.GetDriverByName('GTiff')

    count = 0
    for ti, d in enumerate(dates):
        # if d.year != year_keep:
        #     continue

        a = v[ti, :, :] if layout == 'txy' else v[:, :, ti]
        a = a.filled(nodata if nodata is not None else np.nan) if np.ma.isMaskedArray(a) else np.array(a)

        if not lon_asc:
            a = a[:, ::-1]
        if lat_asc:
            a = np.flipud(a)

        ymd = f"{d.year:04d}{d.month:02d}{d.day:02d}"
        out_tif = os.path.join(out_dir, filename_fmt.format(date=ymd))

        rows, cols = a.shape
        dst = driver.Create(out_tif, cols, rows, 1, gdal.GDT_Float32, options=['TILED=YES', 'COMPRESS=LZW'])
        dst.SetGeoTransform(geotransform)
        dst.SetProjection(wkt)
        band = dst.GetRasterBand(1)
        if nodata is not None and np.isfinite(nodata):
            band.SetNoDataValue(float(nodata))
        band.WriteArray(a)
        band.FlushCache()
        dst = None
        count += 1

    ds.close()
    print(f"完成：{count} 张 2000 年 GeoTIFF → {out_dir}")

def nc2tif():
    import os
    import netCDF4 as nc
    import numpy as np
    from osgeo import gdal, osr, ogr
    import glob
    import os
    from netCDF4 import Dataset, num2date
    os.environ['PROJ_LIB'] = r'C:\Users\asus\Anaconda3\envs\gdal\Library\share\proj'
    os.environ['GDAL_DATA'] = r'C:\Users\asus\Anaconda3\envs\gdal\Library\share'

    nc_daily_to_tif(
        nc_path=r'F:\2025_PCR_RUN\1007\netcdf\totalRunoff_dailyTot_output.nc',
        out_dir=r'E:\risk_result\his_daily_runoff',
        varname='total_runoff',
        user_nodata=None,
        filename_fmt="{date}.tif"
    )

def bin2tif():
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    # ------------- 1. 读 bin -------------
    nx, ny = 4200, 2400
    filename = r'E:\downscale_output\flddph_RP10yr_downscaled.bin'

    a = np.fromfile(filename, dtype=np.float32)
    t = a.size // (ny * nx)
    arr = a.reshape(t, ny, nx)

    # 只写第 1 层（如果 t>1，你可以循环写多层或自己挑）
    data2d = arr[0, :, :].copy()
    data2d[data2d < 0] = np.nan  # 设负值为无效

    # ------------- 2. 填空间信息（你需要根据自己的网格修改这四个值）-------------

    west = 70.0
    north = 55
    dx = 0.016667
    dy = 0.016667

    transform = from_origin(west, north, dx, dy)  # 注意 dy 会在写入时自动变成向南

    # ------------- 3. 写成 GeoTIFF -------------
    out_tif = r'D:\2025research\risk\flddph_RP10yrreal_downscaled.tif'

    with rasterio.open(
            out_tif,
            'w',
            driver='GTiff',
            height=ny,
            width=nx,
            count=1,  # 波段数，这里 1 个
            dtype=data2d.dtype,
            crs='EPSG:4326',  # 如果是经纬度
            transform=transform,
            nodata=np.nan
    ) as dst:
        dst.write(data2d, 1)  # 写入到第 1 波段

    print("已写出 GeoTIFF：", out_tif)

