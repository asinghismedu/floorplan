# planner.py
import os
import math
import heapq
import numpy as np
import cv2
from PIL import Image
import math, heapq


# Optional: if you use pytesseract, make sure it's installed and (on Windows) pointed to the EXE.
import pytesseract
# ✅ set the Windows path (only if it exists)
TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.name == "nt" and os.path.exists(TESS):
    pytesseract.pytesseract.tesseract_cmd = TESS


# ============================== Text Removal (Safer) ==============================
def remove_text_with_tesseract(
    bgr,
    lang="eng",
    mode="paint",          # "paint" (fill white) or "inpaint"
    conf_min=70.0,         # OCR confidence threshold
    h_min=10, h_max=120,   # height filter for text boxes (px)
    ar_min=0.35, ar_max=12.0,  # aspect ratio w/h
    area_min=140,          # min area for a text box (px^2)
    pad_frac=0.12,         # padding around box (fraction of h)
    dilate_px=2,           # grow mask a little
    inpaint_radius=2,      # only used if mode="inpaint"
    edge_veto=True,        # protect walls/linework
    edge_tau=18,           # edge-density threshold (larger => more veto)
):
    """
    Safer OCR text removal:
      - Filters Tesseract boxes by size, aspect, confidence, and area.
      - Optional edge-density veto (don't remove regions that look like walls).
      - "paint" mode sets text areas to white (no Telea smearing).
      - "inpaint" uses TELEA if you prefer seamless fill.
    """
    try:
        import pytesseract
    except Exception:
        return bgr

    H, W = bgr.shape[:2]

    # De-emphasize colored inks before OCR
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    low_sat_mask = (sat <= 90).astype(np.uint8) * 255
    bgr_ocr = cv2.bitwise_and(bgr, bgr, mask=low_sat_mask)
    rgb = cv2.cvtColor(bgr_ocr, cv2.COLOR_BGR2RGB)

    # Tesseract config
    config = (
        r'--oem 3 --psm 6 '
        r'-c tessedit_char_whitelist=abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_/().,:;+% '
    )
    data = pytesseract.image_to_data(rgb, lang=lang, config=config, output_type=pytesseract.Output.DICT)

    # Optional: compute edge density map to veto wall regions
    veto = None
    if edge_veto:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        mag = cv2.GaussianBlur(mag, (5, 5), 0)
        # Normalize then threshold to a boolean veto mask where edges are dense
        m = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        veto = (m >= edge_tau).astype(np.uint8)  # 1 where walls/lines likely

    mask = np.zeros((H, W), dtype=np.uint8)
    n = len(data.get("text", []))

    for i in range(n):
        # confidence
        try:
            conf = float(str(data["conf"][i]))
        except Exception:
            conf = -1.0
        if conf < conf_min:
            continue

        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        if w <= 0 or h <= 0:
            continue

        # geom filters
        if not (h_min <= h <= h_max):
            continue
        ar = w / float(h)
        if not (ar_min <= ar <= ar_max):
            continue
        if w * h < area_min:
            continue

        # padding
        pad = int(round(max(2, pad_frac * h)))
        x0 = max(0, x - pad); y0 = max(0, y - pad)
        x1 = min(W, x + w + pad); y1 = min(H, y + h + pad)

        # veto if region is "edgy" (likely linework)
        if veto is not None:
            patch = veto[y0:y1, x0:x1]
            if patch.size and (patch.mean() > 64):  # ~25% edgy pixels
                continue

        mask[y0:y1, x0:x1] = 255

    if cv2.countNonZero(mask) < 50:
        return bgr

    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, k, 1)
        # Optional open to drop skinny strokes that slipped in
        k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k2, iterations=1)

    if mode == "paint":
        out = bgr.copy()
        out[mask == 255] = (255, 255, 255)
        return out
    else:
        return cv2.inpaint(bgr, mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)


# ============================== Vectorization (SVG + Mask) ==============================
def _preprocess_for_edges(bgr, gaussian=3, block=31, C=10, invert=True, bilateral=True):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if bilateral:
        gray = cv2.bilateralFilter(gray, 7, 50, 50)
    if gaussian and gaussian > 0:
        k = gaussian if gaussian % 2 == 1 else gaussian + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    blk = block if block % 2 == 1 else block + 1
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY,
        blk, C
    )
    edges = cv2.Canny(gray, 40, 120)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, k, 1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, 1)
    return th, edges

def _contours_to_paths(bw, eps_frac=0.002, min_perimeter=20):
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    paths = []
    if hier is None:
        return paths
    for c in cnts:
        per = cv2.arcLength(c, True)
        if per < min_perimeter:
            continue
        eps = eps_frac * per
        approx = cv2.approxPolyDP(c, eps, True)
        pts = [(int(p[0][0]), int(p[0][1])) for p in approx]
        paths.append(pts)
    return paths

def vectorize_walls_to_svg_and_mask(bgr, simplify_eps=1.2, stroke_width=1.0):
    """
    Returns:
        svg_text (str): vector walls as <path> elements
        wall_mask (uint8 0/1): binary mask usable for occupancy
    """
    try:
        import svgwrite
    except Exception:
        svgwrite = None

    H, W = bgr.shape[:2]
    th, edges = _preprocess_for_edges(bgr)

    # Combine edges + threshold so walls are solid
    walls = cv2.bitwise_or(th, edges)
    walls = (walls > 0).astype(np.uint8)

    # Cleanup
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, k, 1)

    # Contours → vector paths
    paths = _contours_to_paths((walls * 255).astype(np.uint8), eps_frac=0.002, min_perimeter=20)

    # Build SVG (if svgwrite available)
    svg_text = ""
    if svgwrite is not None:
        dwg = svgwrite.Drawing(size=(W, H), viewBox=f"0 0 {W} {H}")
        for pts in paths:
            if len(pts) < 2:
                continue
            d = ["M", f"{pts[0][0]},{pts[0][1]}"] + sum([["L", f"{x},{y}"] for (x, y) in pts[1:]], [])
            d.append("Z")
            dwg.add(dwg.path(" ".join(d), fill="none", stroke="#000", stroke_width=stroke_width))
        svg_text = dwg.tostring()

    return svg_text, walls.astype(np.uint8)  # 1=wall, 0=free


# Text-only OCR (uses wall mask to paint walls white)
def ocr_on_text_only(bgr, wall_mask, tess_lang="eng", psm=6, dpi=300, scale=2):
    """
    Paint walls white using wall_mask, then run Tesseract on the residual text.
    Returns raw text string (use image_to_data if boxes are needed).
    """
    try:
        import pytesseract
    except Exception:
        return ""

    safe = bgr.copy()
    safe[wall_mask == 1] = (255, 255, 255)
    up = cv2.resize(safe, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(up, cv2.COLOR_BGR2RGB)
    cfg = f'--oem 3 --psm {psm} -c tessedit_do_invert=0 -c user_defined_dpi={dpi}'
    return pytesseract.image_to_string(rgb, lang=tess_lang, config=cfg)


# ============================== Doors & Occupancy ==============================
# def detect_doors_from_occ(occ, min_gap_px=4, max_gap_px=18, wall_band_px=2):
#     """
#     occ: 1 = wall/obstacle, 0 = free
#     Returns a binary mask (1 where a short "door gap" is detected).
#     Heuristic: short free runs bounded by walls above/below (rows) or left/right (cols).
#     """
#     H, W = occ.shape
#     free = (occ == 0).astype(np.uint8)
#     wall = (occ == 1).astype(np.uint8)
#     doors = np.zeros_like(free)

#     # Row scan → vertical doors
#     for y in range(H):
#         x = 0
#         while x < W:
#             if free[y, x] == 0:
#                 x += 1; continue
#             x0 = x
#             while x < W and free[y, x] == 1:
#                 x += 1
#             x1 = x - 1
#             run = x1 - x0 + 1
#             if min_gap_px <= run <= max_gap_px:
#                 y_up = max(0, y - wall_band_px)
#                 y_dn = min(H - 1, y + wall_band_px)
#                 if wall[y_up, x0:x1+1].mean() > 0.4 and wall[y_dn, x0:x1+1].mean() > 0.4:
#                     doors[y, x0:x1+1] = 1

#     # Column scan → horizontal doors
#     for x in range(W):
#         y = 0
#         while y < H:
#             if free[y, x] == 0:
#                 y += 1; continue
#             y0 = y
#             while y < H and free[y, x] == 1:
#                 y += 1
#             y1 = y - 1
#             run = y1 - y0 + 1
#             if min_gap_px <= run <= max_gap_px:
#                 x_lt = max(0, x - wall_band_px)
#                 x_rt = min(W - 1, x + wall_band_px)
#                 if wall[y0:y1+1, x_lt].mean() > 0.4 and wall[y0:y1+1, x_rt].mean() > 0.4:
#                     doors[y0:y1+1, x] = 1

#     k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
#     doors = cv2.dilate(doors, k, 1)
#     return (doors > 0).astype(np.uint8)


def load_map_to_grid(
    img_bytes,
    threshold=180,
    downscale=1,
    wall_thicken=3,          # how much to dilate edges
    sat_max=60,              # keep only pixels with saturation <= this (0..255)
    min_area=250,            # remove connected components smaller than this
    min_span=12,             # also remove components whose max(width,height) < this
    border_crop_px=8,        # trim this many pixels from all sides (remove screws/frame)
    remove_text=True,        # run OCR→erase labels/arrows
    use_vector_mask=False,   # NEW: use vectorized wall mask for cleaner occupancy
    return_svg=False         # NEW: if True and vector used, return (occ, svg_text)
):
    """
    Build a binary occupancy grid (1=obstacle, 0=free) from a floor-map image.

    Steps:
      1) Read the uploaded image (PNG/JPG) and optionally remove text/labels.
      2) (Optional) Vectorize walls to a crisp mask (if use_vector_mask=True).
      3) Keep only low-saturation pixels (drops colored overlays).
      4) Threshold + Canny edges for outlines; thicken walls; close gaps.
      5) Combine edges with inverted background so interiors are free.
      6) Connected-components cleanup (min_area/min_span).
      7) Optional downscale for speed.

    If use_vector_mask=True, we merge the vector mask with the raster pipeline
    so the walls are gap-free and robust. If return_svg=True, returns (occ, svg_text).
    """
    # Load as BGR
    pil = Image.open(img_bytes).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # Optional border trim early, so both branches see the same crop
    if border_crop_px > 0:
        h0, w0 = bgr.shape[:2]
        bgr = bgr[border_crop_px:h0-border_crop_px, border_crop_px:w0-border_crop_px].copy()

    # Remove words/arrows/logos before edge detection (safer "paint" mode)
    if remove_text:
        bgr = remove_text_with_tesseract(
            bgr, lang="eng",
            mode="paint",          # or "inpaint" for seamless fill
            conf_min=70.0,
            h_min=10, h_max=120,
            ar_min=0.35, ar_max=12.0,
            area_min=140,
            pad_frac=0.12,
            dilate_px=2,
            inpaint_radius=2,
            edge_veto=True,
            edge_tau=18,
        )

    # Optional vectorization to get a clean wall mask (and an SVG if requested)
    svg_text = None
    wall_mask_vec = None
    if use_vector_mask:
        svg_text, wall_mask_vec = vectorize_walls_to_svg_and_mask(bgr)

    # Keep only low-saturation (structural ink mostly gray/black)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    low_sat_mask = (sat <= sat_max).astype(np.uint8) * 255
    bgr2 = cv2.bitwise_and(bgr, bgr, mask=low_sat_mask)
    gray = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)

    # Basic binarization to help fill interiors
    bg = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]

    # Edges of remaining drawing
    edges = cv2.Canny(gray, 40, 120)

    # Thicken walls and close small gaps
    if wall_thicken > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * wall_thicken + 1, 2 * wall_thicken + 1))
        edges = cv2.dilate(edges, k, 1)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=1)

    occ = (edges > 0).astype(np.uint8)

    # Encourage interiors to be free (inverse of background)
    occ = np.clip(occ + (1 - (bg // 255)), 0, 1).astype(np.uint8)

    # If vector mask exists, enforce walls from it
    if wall_mask_vec is not None:
        if wall_mask_vec.shape != occ.shape:
            wall_mask_vec = cv2.resize(wall_mask_vec, (occ.shape[1], occ.shape[0]), interpolation=cv2.INTER_NEAREST)
        occ = np.where(wall_mask_vec == 1, 1, occ).astype(np.uint8)

    # Remove tiny blobs / text remnants using CC filtering by area & span
    num, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    cleaned = np.zeros_like(occ)
    for i in range(1, num):  # 0 is background
        area_i = stats[i, cv2.CC_STAT_AREA]
        w_i = stats[i, cv2.CC_STAT_WIDTH]
        h_i = stats[i, cv2.CC_STAT_HEIGHT]
        if area_i >= min_area and max(w_i, h_i) >= min_span:
            cleaned[labels == i] = 1
    occ = cleaned

    # Optional downscale at the end (keeps features thicker first)
    if downscale > 1:
        H, W = occ.shape
        occ = cv2.resize(occ, (W // downscale, H // downscale), interpolation=cv2.INTER_NEAREST)

    if return_svg:
        return occ, (svg_text or "")
    return occ


def inflate_obstacles(occ, radius_px=2):
    """
    Inflate obstacles by radius_px (safety buffer).
    """
    if radius_px <= 0:
        return occ.copy()
    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dil = cv2.dilate(occ, kernel, iterations=1)
    return (dil > 0).astype(np.uint8)


# ============================== A* & Coverage ==============================
def astar(grid, start, goal, diag=False):
    """
    grid: 0=free, 1=obstacle
    start, goal: (y, x) in grid coords
    diag: allow 8-neighborhood if True
    Returns: list of (y,x) including start & goal, or [] if no path.
    """
    H, W = grid.shape
    sy, sx = start
    gy, gx = goal

    if not _inside(sy, sx, H, W) or not _inside(gy, gx, H, W):
        return []
    if grid[sy, sx] == 1 or grid[gy, gx] == 1:
        return []

    moves4 = [(1,0),(0,1),(-1,0),(0,-1)]
    moves8 = moves4 + [(1,1),(1,-1),(-1,1),(-1,-1)]
    moves = moves8 if diag else moves4

    def h(y, x):
        return math.hypot(gx - x, gy - y)

    gscore = np.full((H, W), np.inf, dtype=float)
    gscore[sy, sx] = 0.0
    came = np.full((H, W, 2), -1, dtype=int)

    pq = []
    heapq.heappush(pq, (h(sy, sx), 0.0, sy, sx))

    while pq:
        f, g, y, x = heapq.heappop(pq)
        if (y, x) == (gy, gx):
            return _reconstruct(came, start, goal)
        for dy, dx in moves:
            ny, nx = y + dy, x + dx
            if not _inside(ny, nx, H, W):
                continue
            if grid[ny, nx] == 1:
                continue
            cost = math.hypot(dx, dy)
            ng = g + cost
            if ng < gscore[ny, nx]:
                gscore[ny, nx] = ng
                came[ny, nx] = [y, x]
                heapq.heappush(pq, (ng + h(ny, nx), ng, ny, nx))
    return []


def _inside(y, x, H, W):
    return 0 <= y < H and 0 <= x < W


def _reconstruct(came, start, goal):
    path = []
    y, x = goal
    sy, sx = start
    while (y, x) != (sy, sx):
        path.append((y, x))
        py, px = came[y, x]
        if py < 0:
            return []
        y, x = py, px
    path.append((sy, sx))
    path.reverse()
    return path


def coverage_serpentine(grid, step=4):
    """
    Very simple coverage: place a lattice of points (every `step` pixels)
    over free cells and connect them in a serpentine order by row.
    Returns a list of (y,x) points. Not obstacle-aware in routing—skips blocked points.
    """
    H, W = grid.shape
    ys = list(range(step//2, H, step))
    xs = list(range(step//2, W, step))

    waypoints = []
    for i, y in enumerate(ys):
        row = []
        for x in xs:
            if grid[y, x] == 0:
                row.append((y, x))
        if i % 2 == 1:
            row.reverse()
        waypoints.extend(row)
    return waypoints


# --- Centerline helpers (add to planner.py) ---
def distance_transform_free(occ):
    """
    occ: uint8, 1=obstacle, 0=free
    returns float32 distance (pixels) from each free cell to the nearest obstacle
    """
    free = (occ == 0).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 3)
    return dist.astype(np.float32)

# ---------- NEW: build a centerline skeleton ----------
def centerline_skeleton(occ, min_clearance_px=1):
    """
    occ: 1=obstacle, 0=free
    Returns skel: uint8 mask with 1's along the medial axis (centerlines).
    Higher min_clearance_px makes skeleton more restrictive to wider corridors only.
    """
    # distance to nearest obstacle for FREE cells
    dist = distance_transform_free(occ)

    # Apply clearance filtering - progressive restriction based on clearance requirement
    keep = (dist >= float(min_clearance_px)).astype(np.uint8)
    
    # For very low clearance, allow more skeleton pixels to show difference
    if min_clearance_px == 1:
        # Be more permissive with skeleton generation for low clearance
        # Use slightly looser local maxima detection
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        local_max = (dist >= cv2.dilate(dist, k3, iterations=1) - 0.5).astype(np.uint8)
    elif min_clearance_px <= 3:
        # Normal local maxima detection for moderate clearance
        k3 = np.ones((3, 3), np.uint8)
        local_max = (dist >= cv2.dilate(dist, k3)).astype(np.uint8)
    else:
        # For high clearance, be more restrictive with local maxima
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        local_max = (dist >= cv2.dilate(dist, k5)).astype(np.uint8)
        # Apply additional clearance requirement for high values
        extra_clearance = (dist >= float(min_clearance_px * 1.2)).astype(np.uint8)
        keep = keep & extra_clearance

    # skeleton = (free-space) ∧ (local maxima) ∧ (clearance kept)
    free = (occ == 0).astype(np.uint8)
    skel = (free & local_max & keep).astype(np.uint8)

    # Apply different morphological operations based on clearance requirement
    k3 = np.ones((3, 3), np.uint8)
    
    if min_clearance_px == 1:
        # For very low clearance, use more aggressive morphology to connect skeleton
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skel = cv2.morphologyEx(skel, cv2.MORPH_CLOSE, k5, iterations=2)
        skel = cv2.morphologyEx(skel, cv2.MORPH_OPEN, k3, iterations=1)
    elif min_clearance_px <= 3:
        # Normal cleanup for moderate clearance
        skel = cv2.morphologyEx(skel, cv2.MORPH_CLOSE, k3, iterations=1)
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skel = cv2.morphologyEx(skel, cv2.MORPH_CLOSE, k5, iterations=1)
        skel = cv2.morphologyEx(skel, cv2.MORPH_OPEN, k3, iterations=1)
    else:
        # Minimal cleanup for high clearance - keep skeleton very restrictive
        skel = cv2.morphologyEx(skel, cv2.MORPH_CLOSE, k3, iterations=1)
    
    return skel  # 1 on centerline, 0 elsewhere

def snap_to_mask(pt, mask, max_search_radius=20):
    """
    pt: (y, x)
    mask: uint8 where 1 = allowed pixels (e.g., skeleton)
    max_search_radius: maximum distance to search for mask pixels
    Returns nearest (y, x) on mask; if mask empty, returns pt unchanged.
    """
    if mask.sum() == 0:
        return pt
    
    y, x = pt
    h, w = mask.shape
    
    # If the point is already on the mask, return it
    if 0 <= y < h and 0 <= x < w and mask[y, x] == 1:
        return pt
    
    # Use distance transform for more efficient nearest neighbor search
    inv_mask = (mask == 0).astype(np.uint8)  # 1 where mask is 0
    dist_transform = cv2.distanceTransform(inv_mask, cv2.DIST_L2, 3)
    
    # Find all skeleton pixels within reasonable search radius
    skeleton_coords = np.where(mask == 1)
    if len(skeleton_coords[0]) == 0:
        return pt
    
    # Calculate distances to all skeleton pixels
    skeleton_points = np.column_stack((skeleton_coords[0], skeleton_coords[1]))
    distances = np.sqrt((skeleton_points[:, 0] - y) ** 2 + (skeleton_points[:, 1] - x) ** 2)
    
    # Filter points within search radius
    within_radius = distances <= max_search_radius
    if not np.any(within_radius):
        # If nothing within radius, take the closest point overall
        closest_idx = np.argmin(distances)
        return int(skeleton_points[closest_idx, 0]), int(skeleton_points[closest_idx, 1])
    
    # Among points within radius, prefer those with better connectivity/clearance
    filtered_points = skeleton_points[within_radius]
    filtered_distances = distances[within_radius]
    
    # For tie-breaking, prefer points with higher distance transform values (more central)
    tie_breaker_scores = []
    for point in filtered_points:
        py, px = int(point[0]), int(point[1])
        # Use a small neighborhood to assess local connectivity
        y_start, y_end = max(0, py - 2), min(h, py + 3)
        x_start, x_end = max(0, px - 2), min(w, px + 3)
        local_skeleton_density = mask[y_start:y_end, x_start:x_end].sum()
        tie_breaker_scores.append(local_skeleton_density)
    
    tie_breaker_scores = np.array(tie_breaker_scores)
    
    # Combined score: prioritize closeness, but break ties with connectivity
    # Normalize distances and connectivity scores to [0,1]
    norm_distances = filtered_distances / (filtered_distances.max() + 1e-6)
    norm_connectivity = tie_breaker_scores / (tie_breaker_scores.max() + 1e-6)
    
    # Lower distance is better, higher connectivity is better
    combined_scores = norm_distances - 0.3 * norm_connectivity
    best_idx = np.argmin(combined_scores)
    
    best_point = filtered_points[best_idx]
    return int(best_point[0]), int(best_point[1])

def astar_on_skeleton(occ, start, goal, diag=False, min_clearance_px=1):
    """
    Plan strictly along the free-space centerline.
    occ: 1=obstacle, 0=free
    start/goal: (y, x) in image coordinates
    Returns list of (y, x) points on the skeleton.
    """
    skel = centerline_skeleton(occ, min_clearance_px=min_clearance_px)

    # Restrict planning to skeleton pixels by treating off-skeleton as obstacles
    grid = (1 - skel).astype(np.uint8)  # 0 on skeleton, 1 elsewhere

    s = snap_to_mask(start, skel)
    g = snap_to_mask(goal, skel)

    # reuse your existing astar(grid, start, goal, diag)
    path = astar(grid, s, g, diag=diag)
    return path, skel

def hybrid_skeleton_clearance(occ, start, goal, diag=False, min_clearance_px=1, clear_bias=2.0, dist=None):
    """
    Hybrid pathfinding that ensures paths follow corridor centerlines.
    First tries skeleton-based planning, then falls back to clearance-based if that fails.
    
    Returns: list of (y,x) points forming a path that follows corridor centers
    """
    # First attempt: try strict skeleton-based path
    path, skel = astar_on_skeleton(occ, start, goal, diag, min_clearance_px)
    
    # If skeleton path worked, return it
    if len(path) > 0:
        return path
    
    # Fallback: use clearance-based A* with strong center bias
    # Use provided distance transform if available, otherwise compute it
    if dist is None:
        dist = distance_transform_free(occ)
    path = astar_clearance(occ, start, goal, diag=diag, dist=dist, clear_bias=clear_bias, min_clearance_px=min_clearance_px)
    
    return path
def optimize_corners(path, occupancy_grid, corner_threshold=45, lookahead_distance=15, safety_margin=3.0):
    """
    Optimize path by cutting corners and straightening segments while respecting safety margins.
    Higher safety margins will result in more conservative, centerline-following paths.
    Lower safety margins allow more aggressive shortcuts closer to walls.
    
    Args:
        path: List of (y, x) points
        occupancy_grid: 0=free, 1=obstacle
        corner_threshold: Angle threshold in degrees to detect corners
        lookahead_distance: How far ahead to look for line-of-sight optimization  
        safety_margin: Minimum distance to maintain from walls (pixels)
    
    Returns:
        Optimized path with safety-margin dependent routing
    """
    if len(path) < 3:
        return path
    
    # Pre-compute distance transform once for efficiency
    dist = distance_transform_free(occupancy_grid)
    
    def is_line_safe_with_clearance(p1, p2, required_clearance):
        """Check if line between two points maintains required clearance from walls"""
        y1, x1 = p1
        y2, x2 = p2
        
        # Bresenham's line algorithm to get all points on the line
        points = []
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        x, y = x1, y1
        n = 1 + dx + dy
        x_inc = 1 if x2 > x1 else -1
        y_inc = 1 if y2 > y1 else -1
        error = dx - dy
        
        dx *= 2
        dy *= 2
        
        for _ in range(n):
            if 0 <= y < occupancy_grid.shape[0] and 0 <= x < occupancy_grid.shape[1]:
                if occupancy_grid[y, x] == 1:  # Hit obstacle
                    return False
                # Check clearance requirement
                if dist[y, x] < required_clearance:
                    return False
                points.append((y, x))
            
            if error > 0:
                x += x_inc
                error -= dy
            else:
                y += y_inc
                error += dx
        
        return True
    
    def find_better_path_point(start_pt, end_pt, required_clearance):
        """Try to find a better intermediate point that maintains clearance"""
        sy, sx = start_pt
        ey, ex = end_pt
        
        # For low safety margins, try to find shortcuts closer to walls
        if required_clearance <= 3.0:
            # Try more aggressive shortcuts - sample points closer to the direct line
            sample_points = []
            for t in np.linspace(0.1, 0.9, 5):
                interp_y = int(sy + t * (ey - sy))
                interp_x = int(sx + t * (ex - sx))
                if (0 <= interp_y < occupancy_grid.shape[0] and 
                    0 <= interp_x < occupancy_grid.shape[1] and
                    occupancy_grid[interp_y, interp_x] == 0 and
                    dist[interp_y, interp_x] >= required_clearance):
                    sample_points.append((interp_y, interp_x))
            
            # Return the first valid shortcut point
            if sample_points:
                return sample_points[0]
        else:
            # For high safety margins, prefer points with higher clearance
            best_point = None
            best_clearance = 0
            
            # Sample points along a wider corridor
            for t in np.linspace(0.2, 0.8, 3):
                base_y = int(sy + t * (ey - sy))
                base_x = int(sx + t * (ex - sx))
                
                # Try points in a small neighborhood around the interpolated point
                for dy in [-2, 0, 2]:
                    for dx in [-2, 0, 2]:
                        test_y = base_y + dy
                        test_x = base_x + dx
                        
                        if (0 <= test_y < occupancy_grid.shape[0] and 
                            0 <= test_x < occupancy_grid.shape[1] and
                            occupancy_grid[test_y, test_x] == 0):
                            
                            clearance = dist[test_y, test_x]
                            if clearance >= required_clearance and clearance > best_clearance:
                                best_clearance = clearance
                                best_point = (test_y, test_x)
            
            if best_point:
                return best_point
        
        return None
    
    # Start optimization
    optimized_path = [path[0]]  # Always include start point
    i = 0
    
    while i < len(path) - 1:
        current_point = path[i]
        
        # Determine how aggressively to optimize based on safety margin
        if safety_margin <= 3.0:
            # Low safety margin: Be more aggressive, allow larger jumps
            max_lookahead = min(len(path) - 1, i + lookahead_distance)
        elif safety_margin <= 5.0:
            # Medium safety margin: Moderate optimization
            max_lookahead = min(len(path) - 1, i + max(3, lookahead_distance // 2))
        else:
            # High safety margin: Conservative optimization, prefer shorter jumps
            max_lookahead = min(len(path) - 1, i + max(2, lookahead_distance // 4))
        
        best_target = i + 1  # Default to next point
        found_shortcut = False
        
        # Try to find the farthest point we can reach safely
        for j in range(i + 2, max_lookahead + 1):
            target_point = path[j]
            
            # Check if direct line is safe
            if is_line_safe_with_clearance(current_point, target_point, safety_margin):
                best_target = j
                found_shortcut = True
            else:
                # If direct line isn't safe, try to find a better intermediate point
                better_point = find_better_path_point(current_point, target_point, safety_margin)
                if better_point and is_line_safe_with_clearance(current_point, better_point, safety_margin):
                    # Add the better intermediate point and continue from there
                    optimized_path.append(better_point)
                    i_next = i  # Stay at current index, will be incremented at end of loop
                    break
                else:
                    # Can't go further safely
                    break
        
        # Add the best reachable point
        if best_target > i:
            optimized_path.append(path[best_target])
            i = best_target
        else:
            # If we couldn't make any progress, move to next point
            optimized_path.append(path[i + 1])
            i += 1
    
    # Ensure we end at the goal
    if optimized_path[-1] != path[-1]:
        optimized_path.append(path[-1])
    
    return optimized_path

def smooth_path_with_corners(path, occupancy_grid, smoothing_window=3, preserve_corners=True):
    """
    Smooth path while preserving sharp corners for direct turns.
    
    Args:
        path: List of (y, x) points
        occupancy_grid: 0=free, 1=obstacle
        smoothing_window: Size of smoothing window
        preserve_corners: Whether to preserve corner sharpness
    
    Returns:
        Smoothed path with preserved corners
    """
    if len(path) < 5:
        return path
    
    def detect_corners(path, angle_threshold=60):
        """Detect corner indices in the path"""
        corners = set()
        for i in range(1, len(path) - 1):
            p1, p2, p3 = path[i-1], path[i], path[i+1]
            
            v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]])
            v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
            
            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                continue
                
            dot_product = np.dot(v1, v2)
            norms = np.linalg.norm(v1) * np.linalg.norm(v2)
            cos_angle = np.clip(dot_product / norms, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            
            if angle > angle_threshold:
                corners.add(i)
        
        return corners
    
    corners = detect_corners(path) if preserve_corners else set()
    smoothed = path.copy()
    
    # Apply smoothing but skip corner points
    for i in range(1, len(path) - 1):
        if preserve_corners and i in corners:
            continue  # Don't smooth corner points
            
        window_start = max(0, i - smoothing_window // 2)
        window_end = min(len(path), i + smoothing_window // 2 + 1)
        
        # Calculate weighted average position
        y_sum = sum(path[j][0] for j in range(window_start, window_end))
        x_sum = sum(path[j][1] for j in range(window_start, window_end))
        count = window_end - window_start
        
        new_y = int(round(y_sum / count))
        new_x = int(round(x_sum / count))
        new_point = (new_y, new_x)
        
        # Only apply smoothing if the new point is still in free space
        if (0 <= new_y < occupancy_grid.shape[0] and 
            0 <= new_x < occupancy_grid.shape[1] and 
            occupancy_grid[new_y, new_x] == 0):
            smoothed[i] = new_point
    
    return smoothed

def astar_clearance(grid, start, goal, diag=False, dist=None, clear_bias=2.0, min_clearance_px=1):
    """
    A* that prefers the middle by penalizing low-clearance cells.
    grid: 0=free, 1=obstacle
    dist: distance transform of free space (same shape as grid)
    clear_bias: larger -> stronger push toward center (try 1.0..5.0)
    min_clearance_px: minimum clearance required - cells below this get massive penalty
    """
    H, W = grid.shape
    sy, sx = start; gy, gx = goal
    if not _inside(sy, sx, H, W) or not _inside(gy, gx, H, W):
        return []
    if grid[sy, sx] == 1 or grid[gy, gx] == 1:
        return []

    moves4 = [(1,0),(0,1),(-1,0),(0,-1)]
    moves8 = moves4 + [(1,1),(1,-1),(-1,1),(-1,-1)]
    moves = moves8 if diag else moves4

    dmax = float(dist.max()) if dist is not None else 1.0
    dmax = max(dmax, 1e-6)

    def h(y, x):
        return math.hypot(gx - x, gy - y)

    def penalty(y, x):
        if dist is None: return 0.0
        clearance_dist = dist[y, x]
        
        # MASSIVE penalty for cells that don't meet minimum clearance requirement
        if clearance_dist < min_clearance_px:
            return clear_bias * 100.0 * (min_clearance_px - clearance_dist + 1.0)
        
        # Standard clearance bias for cells that meet minimum requirement
        c = clearance_dist / dmax  # 0 near wall, 1 at center
        
        # Progressive penalty for getting close to walls
        if c < 0.3:  # Very close to walls
            wall_penalty = clear_bias * 10.0 * (1.0 - c) ** 3  # Cubic penalty!
        elif c < 0.6:  # Moderately close
            wall_penalty = clear_bias * 5.0 * (1.0 - c) ** 2  # Quadratic penalty
        else:  # Safe distance
            wall_penalty = clear_bias * (1.0 - c)  # Original linear penalty
            
        return wall_penalty

    gscore = np.full((H, W), np.inf, dtype=float)
    gscore[sy, sx] = 0.0
    came = np.full((H, W, 2), -1, dtype=int)

    pq = []
    heapq.heappush(pq, (h(sy, sx), 0.0, sy, sx))

    while pq:
        f, g, y, x = heapq.heappop(pq)
        if (y, x) == (gy, gx):
            return _reconstruct(came, start, goal)
        for dy, dx in moves:
            ny, nx = y + dy, x + dx
            if not _inside(ny, nx, H, W): continue
            if grid[ny, nx] == 1:         continue
            step = math.hypot(dx, dy)
            ng = g + step + penalty(ny, nx)
            if ng < gscore[ny, nx]:
                gscore[ny, nx] = ng
                came[ny, nx] = [y, x]
                heapq.heappush(pq, (ng + h(ny, nx), ng, ny, nx))
    return []
