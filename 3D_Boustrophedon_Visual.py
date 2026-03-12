import rasterio
import pyvista as pv
import numpy as np
import package_3D

# 主函数
FID = 25
f1 = 'C:\\Users\\WZL13\\OneDrive\\桌面\\开题文件夹\\（2）数据采集与处理新'
f2 = f'\\三维dem试验数据\\单区域{FID}.tif'
# f = 'C:\\Users\\WZL13\\OneDrive\\桌面\\开题文件夹\\（2）数据采集与处理新\\1源数据文件\\高德DEM8.77m\\矩形区域5\\Level18\\矩形区域5.tif'
# --- 步骤1: 加载DEM并创建地形 ---
with rasterio.open(f1 + f2) as src:
    dem_data = src.read(1)  # dem数据只有一个波段，这里读取波段1，看有多少行和列
    transform = src.transform

    print(f"DEM数据形状 (高度, 宽度): {dem_data.shape}")

    # === 修正版方法：生成与dem_data形状完全匹配的坐标网格 ===
    height, width = dem_data.shape
    # 1. 生成每个像素的行、列索引数组（形状与dem_data相同）
    rows, cols = np.indices(dem_data.shape)  # rows: 0-178, cols: 0-211
    # 2. 计算每个像素中心点的UTM坐标
    # rasterio.transform.xy 需要行列的一维序列，我们将其展平再计算
    xs, ys = rasterio.transform.xy(transform, 
                                   rows.flatten(), 
                                   cols.flatten(), 
                                   offset='center')
    # 3. 将结果重新塑形为与dem_data相同的二维网格
    xx = np.array(xs).reshape(dem_data.shape)  # 形状变为 (179, 212)
    yy = np.array(ys).reshape(dem_data.shape)  # 形状变为 (179, 212)

    print(f"XX坐标数组形状: {xx.shape}, 范围: [{xx.min():.2f}, {xx.max():.2f}]")
    print(f"YY坐标数组形状: {yy.shape}, 范围: [{yy.min():.2f}, {yy.max():.2f}]")

    # 4. 现在三个数组形状完全一致，可以创建网格
    grid = pv.StructuredGrid(xx, yy, dem_data)
    print("地形网格创建成功！")

# --- 步骤2: 使用函数生成覆盖路径 ---
print("\n=== 生成覆盖路径 ===")

# 设置你想要的参数
flight_angle = 45     # 飞行方向角（度，0度为正北）
line_spacing = 8     # 行间距（米）
flight_height = 80.0    # 离地高度（米）

# 调用函数生成路径
path_points, total_cost, coverage_lines = package_3D.generate_terrain_coverage_path(
    dem_data=dem_data,
    transform=transform,
    bounds=src.bounds,   # 直接从打开的src对象获取
    flight_angle_deg=flight_angle,
    line_spacing_m=line_spacing,
    agl_height_m=flight_height,
    turn_mode='simple', # 或 'semicircle or simple'
    climb_weight=3.5
)

# --- 步骤3: 创建三维场景并叠加（修正渲染问题）---
plotter = pv.Plotter()

# 添加按键事件回调函数
def print_camera_params():
    """按'c'键时打印当前相机参数"""
    print("\n" + "="*60)
    print("当前相机参数 (复制到代码中固定视角):")
    print(f"camera_position = {plotter.camera_position}")
    print(f"zoom = {plotter.camera.zoom}")  # 注意：加括号调用方法！
    print("="*60 + "\n")

# 注册'c'键事件
plotter.add_key_event('c', print_camera_params)

# 3a. 【关键修正】添加地形前，打印高度数据范围用于诊断
print("=== 地形数据诊断 ===")
print(f"地形高度范围: [{dem_data.min():.2f}, {dem_data.max():.2f}]")
print(f"地形高度平均值: {dem_data.mean():.2f}")

# 3b. 添加地形，并确保标量（scalars）被正确设置
# 将地形高度数据明确设置为网格的“活动标量”，这是着色的依据
grid.point_data["Elevation"] = dem_data.flatten(order="F") # 按列优先顺序展平
grid.set_active_scalars("Elevation")

# 计算一个更鲜艳的颜色映射范围（避免因数据平坦导致的灰暗）
clim = [dem_data.min(), dem_data.max()]
if clim[1] - clim[0] < 0.01: # 如果高差太小，手动设置一个范围避免灰色
    clim = [clim[0] - 1, clim[1] + 1]

# 添加网格到绘图器，使用鲜艳的配色方案并添加光照
terrain_actor = plotter.add_mesh(
    grid,
    clim=clim,                    # 显式设置颜色映射范围
    cmap='gist_earth',            # 使用高对比度地貌色带
    show_edges=False,             # 关闭网格线避免杂乱
    lighting=True,                # 开启光照
    specular=0.5,                 # 增加一些高光使表面更有立体感
    opacity=1.0                   # 确保不透明
)

# 3c. 创建并添加飞行路径（修正：将点连接成线）
if len(path_points) > 1:
    # 方法A：使用PyVista内置函数（最简单，推荐）
    path_line = pv.lines_from_points(path_points.astype(np.float32))
    path_tube = path_line.tube(radius=1)  # 半径设为1米，更细。实际上得比喷幅小才行
    print(f"使用方法A，成功创建了包含 {path_tube.n_points} 个点的飞行管道。")
    
    # 方法B：手动构建线连接（供理解原理，与方法A效果相同）
    # path_poly = pv.PolyData(path_points.astype(np.float32))
    # # 构建连接信息：[2, 0, 1] 表示用一条线连接第0和第1个点
    # lines = np.hstack([[2, 0, 1], [2, 1, 2]])  # 连接点0->1, 点1->2
    # path_poly.lines = lines
    # path_tube = path_poly.tube(radius=10.0)
    # print(f"使用方法B，成功创建了飞行管道。")
    
    plotter.add_mesh(path_tube, color='yellow', line_width=5, name='flight_path')
    # 额外用红色球体高亮显示路径点本身
    plotter.add_points(path_points, color='red', point_size=15, render_points_as_spheres=True)
    
elif len(path_points) == 1:
    print("警告：路径只有一个点，将显示为点。")
    plotter.add_points(path_points, color='red', point_size=20, render_points_as_spheres=True)
else:
    print("错误：没有有效的路径点。")

# 3d. 添加辅助元素并调整视角
plotter.add_axes(interactive=True)  # 保留坐标系
# plotter.add_bounding_box(color='white', line_width=1)  # 注释掉这行，移除长方体框线
plotter.set_background('black')

# === 固定视角设置（选择一个方法）===
# # 方法1：手动设置固定相机参数（需要根据你的DEM调整）
# # 你可以先运行可视化（方法12都不用），调整后按'c'键记录实际参数，再替换这里然后取消注释
# camera_position = [
#     (761735.4541913937, 2587866.332564044, 1056.0291954149322),  # 相机位置 - 需要根据你的DEM调整
#     (761936.3586459381, 2586318.9862676756, 134.68057250976562),   # 焦点位置 - 需要根据你的DEM调整
#     (-0.38573825112599996, -0.5084768415188686, 0.7698423885817475)  # 上方向（保持Z轴向上）
# ]
# plotter.camera_position = camera_position
# plotter.camera.zoom = 1.15    # 这里手动调整看结果，1是z轴向上

# 方法2：自动计算相机位置（基于地形范围）
bounds = grid.bounds  # 获取地形边界: (xmin, xmax, ymin, ymax, zmin, zmax)
center = [(bounds[0]+bounds[1])/2, (bounds[2]+bounds[3])/2, (bounds[4]+bounds[5])/2]
camera_pos = [center[0] + 1000, center[1] + 1000, center[2] + 1000]  # 从东南上方看
plotter.camera_position = [camera_pos, center, (0, 0, 1)]
plotter.camera.zoom = 1.0

# 3e. 显示窗口
plotter.show()

# # 查看高程数据的地理坐标
r, c = dem_data.shape
found = False
for i in range(r):
    for j in range(c):
        z = dem_data[i, j]
        if z > 0:
            x = xx[i, j]
            y = yy[i, j]
            print(f"像素 (行={i}, 列={j}) 的地理坐标: ({x:.2f}, {y:.2f}), 高程: {z:.2f} m")
            found = True
            break
    if found:
        break