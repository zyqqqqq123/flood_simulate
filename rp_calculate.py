import os
import numpy as np
from scipy.stats import gumbel_r
import glob

#======================
# 用户参数
#======================

# 所有 flddph 年极值文件的位置
INPDIR = r"E:\amax"    # 每个文件是 flddph1993_anmax.bin 这种

# 输出目录
OUTDIR = r"E:\RP_results"
os.makedirs(OUTDIR, exist_ok=True)

# 网格大小
nx, ny = 1440, 720    # 根据你的 map 分辨率自行修改

# 要计算的重现期（单位：年）
RPS = [10, 50, 100]


# 物理无效值阈值
INVALID_MIN = 0.0      # 小于 0 视为无效（可按需要调整）
INVALID_MAX = 1e19     # 大于这个视为无效

# Gumbel 常数 γ
GAMMA = 0.57721566

#======================
# 读取所有 amax 文件
#======================

files = sorted(glob.glob(os.path.join(INPDIR, "*anmax*.bin")))
print("发现年最大文件数量:", len(files))
if len(files) == 0:
    raise RuntimeError("INPDIR 下没有 *anmax*.bin 文件，请检查路径与命名。")

nyear = len(files)
print(f"年份样本数: {nyear}")

# 这里直接一次性读入到 (nyear, ny*nx)
ncell = nx * ny
amax_stack = np.zeros((nyear, ncell), dtype=np.float32)

for i, f in enumerate(files):
    a = np.fromfile(f, dtype=np.float32)
    if a.size != ncell:
        raise RuntimeError(f"{f} 大小不匹配：读到 {a.size}，应为 {ncell}")
    amax_stack[i, :] = a

# 设定无效值为 NaN
amax_stack[(amax_stack < INVALID_MIN) | (amax_stack > INVALID_MAX)] = np.nan

#======================
# 计算 Gumbel 参数（向量化）
#======================

# 对每个像元的年极值序列求均值和标准差（跳过 NaN）
mean = np.nanmean(amax_stack, axis=0)    # shape = (ncell,)
std  = np.nanstd(amax_stack, axis=0)     # shape = (ncell,)

# 若某格点全为 NaN，则 mean/std 也是 NaN
# Gumbel 矩法估计：
# scale β ≈ std * sqrt(6)/π
# loc   μ ≈ mean - γ * β
beta = std * np.sqrt(6.0) / np.pi
mu   = mean - GAMMA * beta

#======================
# 计算不同重现期下的水深
#======================

RP_maps = {}

for rp in RPS:
    # 对应概率：p = 1 - 1/RP
    p = 1.0 - 1.0 / float(rp)

    # Gumbel 分位数：x_p = μ - β * ln(-ln(p))
    # 注意：p 必须在 (0,1) 内，这里 rp>=2 时没问题
    with np.errstate(divide="ignore", invalid="ignore"):
        q = mu - beta * np.log(-np.log(p))

    # 负值/不合理值可以视需要截断为 0 或 NaN
    q[(q < 0) | (~np.isfinite(q))] = np.nan

    RP_maps[rp] = q.reshape(ny, nx).astype(np.float32)

#======================
# 写出结果
#======================

for rp, arr in RP_maps.items():
    fout = os.path.join(OUTDIR, f"flddph_RP{rp}yr_gumbel.bin")
    arr.tofile(fout)
    print("写出:", fout)

print("全部完成。")