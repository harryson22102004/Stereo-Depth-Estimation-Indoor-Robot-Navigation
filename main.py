import numpy as np
 
def compute_disparity_map(left_img, right_img, max_disp=64, block=15):
    """Block matching stereo disparity computation."""
    h, w = left_img.shape[:2]
    disparity = np.zeros((h, w), dtype=np.float32)
    half = block // 2
    for y in range(half, h - half):
        for x in range(half + max_disp, w - half):
            template = left_img[y-half:y+half+1, x-half:x+half+1].astype(float)
            best_disp = 0; best_cost = float('inf')
            for d in range(max_disp):
                if x - d - half < 0: break
                patch = right_img[y-half:y+half+1, x-d-half:x-d+half+1].astype(float)
                if patch.shape != template.shape: continue
                cost = np.mean(np.abs(template - patch))
                if cost < best_cost: best_cost = cost; best_disp = d
            disparity[y, x] = best_disp
    return disparity
 
def disparity_to_depth(disparity, focal_length=700.0, baseline=0.12):
    """Convert disparity map to depth map (meters)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.where(disparity > 0,
                         focal_length * baseline / disparity, 0)
    return depth
 
def reconstruct_3d(depth, cx=320, cy=240, fx=700, fy=700):
    """Back-project depth map to 3D point cloud."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    Z = depth
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    pts = np.stack([X, Y, Z], axis=-1)
    return pts[Z > 0]
 
# Simulate stereo images
np.random.seed(42)
h, w = 60, 80
left = np.random.randint(50, 200, (h, w), dtype=np.uint8)
right = np.roll(left, -8, axis=1)  # 8-pixel disparity
disp = compute_disparity_map(left, right, max_disp=16, block=5)
depth = disparity_to_depth(disp, focal_length=700, baseline=0.12)
pts = reconstruct_3d(depth)
print(f"Disparity range: {disp.min():.1f} – {disp.max():.1f} px")
print(f"Depth range: {depth[depth>0].min():.2f} – {depth[depth>0].max():.2f} m")
print(f"3D points reconstructed: {len(pts)}")
