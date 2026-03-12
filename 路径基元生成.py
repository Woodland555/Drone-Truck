"""
批量处理所有区域的CAPG全流程（等高线提取 → 基元生成 → ATSP优化 → 最终路径）
兼容旧版基元文件（使用 'points' 键）
"""

import numpy as np
import joblib
import pandas as pd
from pathlib import Path
from skimage import measure
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
import random
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ========== 配置 ==========
BASE_PATH = Path(r".")
DEM_10M_FILE = BASE_PATH / "nanling_final_matrix_10m_fixed.csv"
GROUP_FILE = BASE_PATH / "region_groups.pkl"
OUTPUT_DIR = BASE_PATH / "capg_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# 能量模型参数
PIXEL_MPS = 10.0
H_RATE = 9.36
V_RATE = 10.55
ABS_V_RATE = 9.0
BASE_SPEED_MPS_XY = 10.0
SPEED_MPS_Z = 5.0

# 基元生成参数
DELTA_H = 5.0
S_G = 10
L_MAX = 80
RHO_MIN = 0.2
FOOTPRINT_RADIUS = 5
MAX_ITER = 1000
EARLY_STOP_PATIENCE = 50
ENABLE_SECOND_PHASE = True

# ATSP求解参数
ATSP_TIME_LIMIT_SECONDS = 60

# ========== 能量计算函数 ==========
def energy(p1, p2, elev_arr):
    r1, c1 = int(p1[0]), int(p1[1])
    r2, c2 = int(p2[0]), int(p2[1])
    if not (0 <= r1 < elev_arr.shape[0] and 0 <= c1 < elev_arr.shape[1]):
        return 1e6, 1e6
    if not (0 <= r2 < elev_arr.shape[0] and 0 <= c2 < elev_arr.shape[1]):
        return 1e6, 1e6
    h1 = elev_arr[r1, c1]
    h2 = elev_arr[r2, c2]
    dz = h2 - h1
    dxy = np.hypot(r1 - r2, c1 - c2) * PIXEL_MPS
    h_energy = dxy * H_RATE
    if dz >= 0:
        v_energy = dz * V_RATE
    else:
        v_energy = dz * ABS_V_RATE
    total = h_energy + v_energy
    t = dxy / BASE_SPEED_MPS_XY + abs(dz) / SPEED_MPS_Z
    return total, t

# ========== 基元生成相关函数 ==========
def mark_footprint(coverage, mask, r, c, radius):
    r0, c0 = int(r), int(c)
    for dr in range(-radius, radius+1):
        for dc in range(-radius, radius+1):
            if dr**2 + dc**2 <= radius**2:
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr, cc]:
                    coverage[rr, cc] = True

def grow_along_contour(contour, start_idx, direction, coverage, mask, dem_sub, max_len, rho, radius):
    pts = []
    idx = start_idx
    length = len(contour)
    covered_before = coverage.copy()
    while len(pts) < max_len:
        r, c = contour[idx]
        pts.append((int(r), int(c)))
        mark_footprint(coverage, mask, r, c, radius)
        if len(pts) % S_G == 0:
            newly = np.sum(coverage & ~covered_before)
            if newly / (S_G * (2*radius)) < rho:
                break
        idx = (idx + direction) % length
        if idx == start_idx:
            break
    return pts

def generate_primitives_for_region(dem_sub, mask, bbox_offset):
    rmin, cmin = bbox_offset
    coverage = np.zeros(dem_sub.shape, dtype=bool)
    primitives = []
    total_pixels = np.sum(mask)

    iteration = 0
    last_coverage = 0
    no_improve = 0

    while iteration < MAX_ITER:
        iteration += 1
        uncovered = np.argwhere((~coverage) & mask)
        if len(uncovered) == 0:
            break
        seed = uncovered[np.random.randint(len(uncovered))]
        r0, c0 = seed

        h0 = dem_sub[r0, c0]
        target_band = round(h0 / DELTA_H) * DELTA_H
        contours = measure.find_contours(dem_sub, level=target_band)
        if not contours:
            continue

        best_contour = None
        best_dist = np.inf
        for c in contours:
            dists = np.sqrt((c[:,0]-r0)**2 + (c[:,1]-c0)**2)
            d = np.min(dists)
            if d < best_dist:
                best_dist = d
                best_contour = c
        if best_contour is None:
            continue

        dists = np.sqrt((best_contour[:,0]-r0)**2 + (best_contour[:,1]-c0)**2)
        start_idx = np.argmin(dists)

        forward = grow_along_contour(best_contour, start_idx, 1,
                                     coverage, mask, dem_sub, L_MAX, RHO_MIN, FOOTPRINT_RADIUS)
        backward = grow_along_contour(best_contour, start_idx, -1,
                                      coverage, mask, dem_sub, L_MAX, RHO_MIN, FOOTPRINT_RADIUS)
        backward.reverse()
        if forward and backward:
            if forward[0] == backward[-1]:
                pts_local = backward[:-1] + forward
            else:
                pts_local = backward + forward
        elif forward:
            pts_local = forward
        elif backward:
            pts_local = backward
        else:
            continue

        if len(pts_local) < 10:
            continue

        # 转换为全局坐标（带海拔）
        points_global = [(r + rmin, c + cmin, dem_sub[r, c]) for (r, c) in pts_local]
        primitives.append({
            'height': target_band,
            'points_global': points_global
        })

        current_cov = np.sum(coverage) / total_pixels
        if current_cov > last_coverage + 1e-4:
            last_coverage = current_cov
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE:
            break

    # 第二阶段：强制覆盖剩余像素
    if ENABLE_SECOND_PHASE:
        uncovered = np.argwhere((~coverage) & mask)
        for (r0, c0) in uncovered:
            if coverage[r0, c0]:
                continue
            mark_footprint(coverage, mask, r0, c0, FOOTPRINT_RADIUS)
            h = dem_sub[r0, c0]
            target_band = round(h / DELTA_H) * DELTA_H
            points_global = [(r0 + rmin, c0 + cmin, h)]
            primitives.append({
                'height': target_band,
                'points_global': points_global
            })

    return primitives, coverage

# ========== ATSP优化函数 ==========
def solve_atsp_for_primitives(primitives, elev_full):
    n = len(primitives)
    if n == 0:
        return [], 0.0
    if n == 1:
        return [0], 0.0

    starts = []
    ends = []
    for p in primitives:
        pts = p['points_global']
        starts.append((int(pts[0][0]), int(pts[0][1])))
        ends.append((int(pts[-1][0]), int(pts[-1][1])))

    cost_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                e, _ = energy(ends[i], starts[j], elev_full)
                cost_matrix[i, j] = e

    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(cost_matrix[from_node, to_node] * 100)

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = ATSP_TIME_LIMIT_SECONDS

    solution = routing.SolveWithParameters(search_parameters)
    if solution:
        index = routing.Start(0)
        route = []
        while not routing.IsEnd(index):
            route.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
        total_cost_scaled = solution.ObjectiveValue()
        total_cost = total_cost_scaled / 100.0
        return route, total_cost
    else:
        return list(range(n)), 0.0

# ========== 计算路径总能耗和时间 ==========
def compute_path_energy_time(path_points, elev_full):
    total_energy = 0.0
    total_time = 0.0
    for i in range(len(path_points)-1):
        p1 = (path_points[i][0], path_points[i][1])
        p2 = (path_points[i+1][0], path_points[i+1][1])
        e, t = energy(p1, p2, elev_full)
        total_energy += e
        total_time += t
    return total_energy, total_time

# ========== 主循环 ==========
def main():
    print("加载全局DEM...")
    elev_full = np.loadtxt(DEM_10M_FILE, delimiter=',')

    print("加载区域分组信息...")
    groups = joblib.load(GROUP_FILE)
    region_ids = sorted(groups.keys())
    print(f"共 {len(region_ids)} 个区域")

    results = []

    for rid in tqdm(region_ids, desc="处理区域"):
        info = groups[rid]
        bbox = info['bbox']
        rmin, rmax, cmin, cmax = bbox

        # 检查基元文件是否已存在
        prim_file = OUTPUT_DIR / f"region_{rid}_primitives_earlystop.pkl"
        if prim_file.exists():
            primitives = joblib.load(prim_file)
            # 兼容旧格式：如果只有 'points' 键，则转换为全局坐标
            if primitives and 'points_global' not in primitives[0]:
                print(f"\n区域 {rid} 基元文件为旧格式，正在转换为全局坐标...")
                new_prims = []
                for p in primitives:
                    if 'points' in p:
                        pts_local = p['points']
                        points_global = []
                        for (r, c) in pts_local:
                            gr = int(r) + rmin
                            gc = int(c) + cmin
                            h = elev_full[gr, gc]
                            points_global.append((gr, gc, h))
                        new_p = {
                            'height': p.get('height', 0),
                            'points_global': points_global
                        }
                        new_prims.append(new_p)
                    else:
                        new_prims.append(p)  # 如果已经有 points_global 则保留
                primitives = new_prims
                # 可选：将转换后的格式保存回文件，避免下次重复转换
                joblib.dump(primitives, prim_file)
        else:
            print(f"\n区域 {rid} 基元文件缺失，开始生成...")
            pixels = info['pixels']
            dem_sub = elev_full[rmin:rmax+1, cmin:cmax+1].copy()
            mask = np.zeros(dem_sub.shape, dtype=bool)
            for gr, gc in pixels:
                mask[gr - rmin, gc - cmin] = True

            primitives, coverage = generate_primitives_for_region(dem_sub, mask, (rmin, cmin))
            if not primitives:
                print(f"警告：区域 {rid} 未生成任何基元")
                continue
            joblib.dump(primitives, prim_file)

        # 检查最优顺序文件是否存在
        route_file = OUTPUT_DIR / f"region_{rid}_optimal_route.pkl"
        if not route_file.exists():
            print(f"区域 {rid} 最优顺序文件缺失，开始ATSP优化...")
            optimal_order, transfer_energy = solve_atsp_for_primitives(primitives, elev_full)
            joblib.dump({'route': optimal_order, 'cost_original': transfer_energy}, route_file)
        else:
            route_data = joblib.load(route_file)
            optimal_order = route_data['route']

        # 检查最终路径文件是否存在
        path_file = OUTPUT_DIR / f"region_{rid}_final_path.csv"
        if not path_file.exists():
            print(f"区域 {rid} 最终路径文件缺失，开始生成...")
            path_points = []
            for idx in optimal_order:
                path_points.extend(primitives[idx]['points_global'])
            total_energy, total_time = compute_path_energy_time(path_points, elev_full)

            # 保存路径，列名统一为 altitude_m
            df = pd.DataFrame(path_points, columns=['row_global', 'col_global', 'altitude_m'])
            df.to_csv(path_file, index=False)
        else:
            # 读取已存在的路径文件，列名应为 altitude_m
            df = pd.read_csv(path_file)
            # 检查列名，确保使用 altitude_m
            if 'altitude_m' not in df.columns:
                # 如果列名是 altitude，则重命名
                if 'altitude' in df.columns:
                    df.rename(columns={'altitude': 'altitude_m'}, inplace=True)
                else:
                    raise KeyError(f"区域 {rid} 的路径文件缺少海拔列，请检查列名")
            path_points = df[['row_global', 'col_global', 'altitude_m']].values.tolist()
            total_energy, total_time = compute_path_energy_time(path_points, elev_full)

        # 计算覆盖率（用基元点重新标记）
        pixels = info['pixels']
        dem_sub = elev_full[rmin:rmax+1, cmin:cmax+1].copy()
        mask = np.zeros(dem_sub.shape, dtype=bool)
        for gr, gc in pixels:
            mask[gr - rmin, gc - cmin] = True
        coverage_check = np.zeros(dem_sub.shape, dtype=bool)
        for p in primitives:
            for (gr, gc, _) in p['points_global']:
                rr = gr - rmin
                cc = gc - cmin
                if 0 <= rr < dem_sub.shape[0] and 0 <= cc < dem_sub.shape[1]:
                    mark_footprint(coverage_check, mask, rr, cc, FOOTPRINT_RADIUS)
        cov_ratio = np.sum(coverage_check) / np.sum(mask) if np.sum(mask) > 0 else 0

        results.append({
            'region_id': rid,
            'num_primitives': len(primitives),
            'total_energy_j': total_energy,
            'total_time_s': total_time,
            'coverage': cov_ratio
        })

    # 保存新的汇总表
    df = pd.DataFrame(results)
    output_file = OUTPUT_DIR / "all_regions_summary_corrected.csv"
    df.to_csv(output_file, index=False)
    print(f"\n新的汇总表已保存至: {output_file}")
    print(df.head())
    print(f"平均能耗: {df['total_energy_j'].mean():.2f} J")
    print(f"平均时间: {df['total_time_s'].mean():.2f} s")
    print(f"平均覆盖率: {df['coverage'].mean()*100:.2f}%")

if __name__ == "__main__":
    main()