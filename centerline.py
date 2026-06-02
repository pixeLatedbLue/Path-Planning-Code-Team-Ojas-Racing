import numpy as np
from scipy.spatial import Delaunay

def find_centerline(left_cones, right_cones, start_xy=None,
                    max_edge_length=7.0, smooth_window=5, n_points=200):
    left_cones = np.asarray(left_cones, dtype=float)
    right_cones = np.asarray(right_cones, dtype=float)
    #cones in one array
    all_cones = np.vstack([left_cones, right_cones])
    side = np.array([0] * len(left_cones) + [1] * len(right_cones))
    #delaunay triangulation of all nodes
    triangulation = Delaunay(all_cones)
    #checking length of edge of left to right cone for midpoint removal (not too long)
    midpoints = []
    for triangle in triangulation.simplices:
        for k in range(3):
            a = triangle[k]
            b = triangle[(k + 1) % 3]
            if side[a] != side[b]:                       
                edge_length = np.linalg.norm(all_cones[a] - all_cones[b])
                if edge_length <= max_edge_length:
                    midpoints.append((all_cones[a] + all_cones[b]) / 2)
    midpoints = np.array(midpoints)
    #duplicate midpoint removed
    midpoints = remove_duplicates(midpoints)
    #creating centreline and removing noise
    ordered = order_by_nearest_neighbour(midpoints, start_xy)
    ordered = smooth_loop(ordered, smooth_window)
    centerline = resample_loop(ordered, n_points)
    return centerline
def remove_duplicates(points, tolerance=0.01):
    kept = []
    for p in points:
        if all(np.linalg.norm(p - q) > tolerance for q in kept):
            kept.append(p)
    return np.array(kept)
def order_by_nearest_neighbour(points, start_xy=None):
    n = len(points)
    if start_xy is None:
        start_index = 0
    else:
        start_xy = np.asarray(start_xy, dtype=float)
        distances_to_start = [np.linalg.norm(p - start_xy) for p in points]
        start_index = int(np.argmin(distances_to_start))
    order = [start_index]
    remaining = set(range(n)) - {start_index}
    while remaining:
        last_point = points[order[-1]]
        nearest = min(remaining,
                      key=lambda i: np.linalg.norm(points[i] - last_point))
        order.append(nearest)
        remaining.remove(nearest)
    return points[order]
def smooth_loop(points, window):
    if window < 2:
        return points
    n = len(points)
    half = window // 2
    smoothed = np.zeros_like(points)
    for i in range(n):
        neighbours = [(i + j) % n for j in range(-half, half + 1)]
        smoothed[i] = points[neighbours].mean(axis=0)
    return smoothed
def resample_loop(points, n_points):
    loop = np.vstack([points, points[0]])               # close the loop
    step = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(step)])
    wanted = np.linspace(0.0, distance[-1], n_points, endpoint=False)
    x = np.interp(wanted, distance, loop[:, 0])
    y = np.interp(wanted, distance, loop[:, 1])
    return np.column_stack([x, y])