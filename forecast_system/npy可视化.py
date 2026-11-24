import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.interpolate import griddata

# 读取numpy数组文件
data1 = np.load('/home/ai01/forecast_system/nppv_deta/day_001.npy')

# 创建图像和轴对象
fig, ax = plt.subplots(figsize=(3, 3), dpi=440)

# 显示图像，使用jet'色彩映射和对数规范化
im = ax.imshow(data1, cmap='jet')
# im = ax.imshow(data1, cmap='jet', norm=LogNorm())

# 删除坐标轴
ax.axis('off')

# 确保整个图像都在输出范围内
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
# 保存图像，无边距，保持100x100像素
fig.savefig('npy.png', dpi=440, pad_inches=0, bbox_inches='tight')
# transparent=True,

# 显示图形（可选）
plt.show()


