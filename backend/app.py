# app.py
import io, csv, math
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
import plotly.graph_objects as go
from streamlit_image_coordinates import streamlit_image_coordinates
import time


# Consolidated planner imports (single block)
from planner import (
    load_map_to_grid,
    inflate_obstacles,
    # astar,
    coverage_serpentine,
    distance_transform_free,
    astar_clearance,
    astar_on_skeleton,
    hybrid_skeleton_clearance,
    optimize_corners,
    smooth_path_with_corners,
)

# NEW: we use cv2 here for vectorization helpers
import cv2
import svgwrite

# ==================== Vectorization helpers (self-contained) ====================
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

    # Build SVG
    dwg = svgwrite.Drawing(size=(W, H), viewBox=f"0 0 {W} {H}")
    for pts in paths:
        if len(pts) < 2:
            continue
        d = ["M", f"{pts[0][0]},{pts[0][1]}"] + sum([["L", f"{x},{y}"] for (x, y) in pts[1:]], [])
        d.append("Z")
        dwg.add(dwg.path(" ".join(d), fill="none", stroke="#000", stroke_width=stroke_width))
    svg_text = dwg.tostring()

    return svg_text, walls.astype(np.uint8)  # 1=wall, 0=free

# ==================== Page & state ====================
st.set_page_config(page_title="Floor Robot Planner", layout="wide")

# persist default planner mode
if "planner_mode" not in st.session_state:
    st.session_state.planner_mode = "Shortest Path (A*)"

# store clicks for manual holes
if "manual_hole_pts" not in st.session_state:
    st.session_state.manual_hole_pts = []

# ==================== Sidebar ====================
with st.sidebar:
    st.header("Map cleanup & grid")
    threshold = st.slider("Binarize threshold", 0, 255, 180, 1)
    downscale = st.selectbox("Downscale (speed-up on huge images)", [1, 2, 3, 4], index=1)

    # Obstacle inflation control
    st.markdown("### Obstacle Inflation")
    inflate_px = st.slider("Obstacle inflation (px)", 0, 20, 0, 1,
                           help="Safety buffer around obstacles - paths will avoid walls by this distance")

    # advanced cleanup
    remove_text = st.checkbox("Remove text (OCR)", value=False)
    sat_max = st.slider("Max saturation kept", 0, 255, 100, 1)
    wall_thicken = st.slider("Wall thicken (dilate px)", 0, 10, 3, 1)
    min_area = st.slider("Min blob area (px)", 0, 2000, 300, 50)
    min_span = st.slider("Min blob span (px)", 0, 64, 14, 2)
    border_crop = st.slider("Border crop (px)", 0, 50, 10, 1)

    # NEW: Vectorization toggle
    st.markdown("---")
    use_vector = st.checkbox("Use vectorized walls (SVG-based)", True)
    offer_svg_dl = st.checkbox("Offer walls.svg download", True)

    st.markdown("---")
    # (Door functionality removed)

    # ---------------- Manual Holes ----------------
    st.header("Manual Holes")
    enable_manual = st.checkbox("Enable hole tool", True)
    hole_radius = st.slider("Hole radius (px)", 1, 30, 6, 1)

    if st.button("Undo last hole"):
        if st.session_state.get("manual_hole_pts"):
            st.session_state.manual_hole_pts.pop()

    if st.button("Clear all holes", key="clear_holes_btn"):
        st.session_state.manual_hole_pts = []

    st.caption(f"Holes: {len(st.session_state.get('manual_hole_pts', []))}")

    st.markdown("---")
    st.header("Planner")
    st.session_state.planner_mode = st.radio(
        "Mode", ["Shortest Path (A*)", "Coverage (Serpentine)"],
        index=0, key="mode_radio"
    )

    # Pathfinding algorithm selection
    pathfinding_method = st.radio(
        "Pathfinding Algorithm",
        ["Centerline-First (Hybrid)", "Clearance-Based", "Skeleton Only"],
        index=0,  # default to hybrid
        help="Centerline-First follows corridor centers. Clearance-Based allows more flexibility. Skeleton Only is strictest."
    )

    diag = st.checkbox("Allow diagonal (A*)", True)
    serp_step = st.slider("Coverage step (px)", 2, 32, 8, 1)

mode = st.session_state.get("planner_mode", "Shortest Path (A*)")

st.title("🧭 Floor Map → Path Planner")
st.caption("Upload a floor plan image; get shortest path or a simple coverage path.")

# ==================== File upload ====================
uploaded = st.file_uploader("Upload floor map (PNG/JPG)", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Upload a map to begin.")
    st.stop()

# Keep a copy of the ORIGINAL image for overlay later
orig_img_pil = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
orig_W, orig_H = orig_img_pil.size

# ==================== Helpers ====================
def _to_grid_yx(click_dict, displayed_width_px, grid_w, grid_h):
    """Map widget click (x,y in displayed image) back to grid coords (y,x)."""
    if click_dict is None:
        return None
    cx, cy = click_dict["x"], click_dict["y"]
    scale = grid_w / displayed_width_px
    gx = int(round(cx * scale))
    gy = int(round(cy * scale))
    return (int(np.clip(gy, 0, grid_h - 1)), int(np.clip(gx, 0, grid_w - 1)))

# ==================== Build occupancy + manual holes ====================
img_bytes = io.BytesIO(uploaded.getvalue())

# Build occupancy (vector walls fused inside) + SVG from the SAME processed image
want_svg = bool(use_vector and offer_svg_dl)
res = load_map_to_grid(
    img_bytes,
    threshold=threshold,
    downscale=downscale,
    remove_text=remove_text,
    sat_max=sat_max,
    wall_thicken=wall_thicken,
    min_area=min_area,
    min_span=min_span,
    border_crop_px=border_crop,
    use_vector_mask=use_vector,   # tie to checkbox
    return_svg=want_svg           # only ask for SVG if needed
)

# handle both return shapes: either `occ` or `(occ, svg_text)`
if isinstance(res, tuple):
    occ_from_fn, svg_text = res
else:
    occ_from_fn, svg_text = res, None

# optional download
if svg_text and offer_svg_dl:
    st.download_button("Download vectorized walls (SVG)", svg_text,
                       "walls.svg", "image/svg+xml")

occ_raw = occ_from_fn.copy()
occ = occ_raw.copy()

# Manual hole brush (pre-inflation view)
st.subheader("Manual holes (click to carve a circular free hole)")
click_img = (255 - occ * 255).astype(np.uint8)[..., None].repeat(3, 2)
hole_click = streamlit_image_coordinates(click_img, key="manual_hole_canvas", width=min(900, occ.shape[1]))

if enable_manual and hole_click:
    gy, gx = _to_grid_yx(hole_click, min(900, occ.shape[1]), occ.shape[1], occ.shape[0])
    st.session_state.manual_hole_pts.append((gy, gx))

# Build manual holes mask and apply (each click = circular free hole)
# Carve holes directly into occupancy before inflation
if st.session_state.manual_hole_pts:
    for (yy, xx) in st.session_state.manual_hole_pts:
        if 0 <= yy < occ.shape[0] and 0 <= xx < occ.shape[1]:
            cv2.circle(occ, (xx, yy), int(hole_radius), 0, thickness=-1)


# ==================== Obstacle Inflation ====================
# Apply obstacle inflation if enabled
if inflate_px > 0:
    occ_inf = inflate_obstacles(occ, radius_px=int(inflate_px))
else:
    occ_inf = occ.copy()

# Re-carve holes after inflation so they stay open
if st.session_state.manual_hole_pts:
    for (yy, xx) in st.session_state.manual_hole_pts:
        if 0 <= yy < occ_inf.shape[0] and 0 <= xx < occ_inf.shape[1]:
            cv2.circle(occ_inf, (xx, yy), int(hole_radius), 0, thickness=-1)
with st.sidebar:
    st.markdown("---")
    clear_bias = st.slider("Centerline bias (higher = more centered)",
                           0.0, 10.0, 6.0, 0.1)

    # Routing clearance control
    st.markdown("### Routing Parameters")

    # Quick test buttons with session state
    st.markdown("**Quick Tests:**")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Test: 1px clearance", key="test_1px"):
            st.session_state.routing_clearance_override = 1
    with col_b:
        if st.button("Test: 8px clearance", key="test_8px"):
            st.session_state.routing_clearance_override = 8

    # Use override value if set, otherwise use slider
    default_clearance = st.session_state.get('routing_clearance_override', 2)
    routing_clearance = st.slider("Routing clearance (px)", 1, 15, default_clearance, 1,
                                  help="Minimum clearance from walls for path planning")

    # Clear override after slider is set
    if 'routing_clearance_override' in st.session_state:
        del st.session_state.routing_clearance_override

    # Debug visualizations toggle
    st.markdown("### Debug Visualizations")
    show_debug = st.checkbox("Show debug overlays", value=True,
                             help="Display obstacle inflation, distance transform, and clearance visualizations")

# --- clearance map on processed occupancy (after inflation) ---
dist = distance_transform_free(occ_inf)

with st.sidebar:
    # Corner optimization controls
    st.markdown("### Path Optimization")
    optimize_path = st.checkbox("Optimize path for safety", value=False,
                                help="Removes redundant waypoints while maintaining safe distance from walls (centerline following)")
    if optimize_path:
        safety_margin = st.slider("Safety margin from walls (px)", 2.0, 8.0, 4.0, 0.5,
                                  help="Minimum distance to maintain from walls for robot safety")
        lookahead_dist = st.slider("Conservative lookahead (px)", 3, 15, 8, 1,
                                   help="How far to look ahead (lower = more conservative)")

H, W = occ.shape
st.write(f"Grid size: **{W}×{H} px** (after downscale x{downscale})")

# ==================== Path planning ====================
# Visualization base (white=free, black=obstacle)
vis = (255 - occ_inf * 255).astype(np.uint8)
vis_rgb = np.stack([vis, vis, vis], axis=2)

path, ok = [], False
msg = "Waiting for Start & Goal clicks..." if mode == "Shortest Path (A*)" else ""

start_yx = None
goal_yx = None

if mode == "Shortest Path (A*)":
    st.subheader("Click to set Start & Goal")
    colA, colB = st.columns(2)
    with colA:
        st.caption("1) Click START on the map")
        start_click = streamlit_image_coordinates(vis_rgb, key="start_pick", width=min(900, W))
    with colB:
        st.caption("2) Click GOAL on the map")
        goal_click = streamlit_image_coordinates(vis_rgb, key="goal_pick", width=min(900, W))

    if "start_yx" not in st.session_state: st.session_state.start_yx = None
    if "goal_yx" not in st.session_state:  st.session_state.goal_yx  = None

    if start_click:
        st.session_state.start_yx = _to_grid_yx(start_click, min(900, W), W, H)
    if goal_click:
        st.session_state.goal_yx  = _to_grid_yx(goal_click,  min(900, W), W, H)

    start_yx = st.session_state.start_yx
    goal_yx  = st.session_state.goal_yx
    st.write(f"Start: {start_yx} | Goal: {goal_yx}")

    if start_yx and goal_yx:
        sy, sx = start_yx; gy, gx = goal_yx
        if occ_inf[sy, sx] == 1 or occ_inf[gy, gx] == 1:
            msg = "❌ Start or Goal is on an obstacle (black). Click inside white free space."
        else:
            # Choose pathfinding algorithm based on user selection
            if pathfinding_method == "Centerline-First (Hybrid)":
                path = hybrid_skeleton_clearance(
                    occ_inf, start=(sy, sx), goal=(gy, gx), diag=diag,
                    min_clearance_px=routing_clearance, clear_bias=clear_bias, dist=dist
                )
                algo_name = "Hybrid"
            elif pathfinding_method == "Skeleton Only":
                path, _ = astar_on_skeleton(
                    occ_inf, start=(sy, sx), goal=(gy, gx), diag=diag, min_clearance_px=routing_clearance
                )
                algo_name = "Skeleton"

                # Automatic fallback if skeleton-only fails
                if len(path) == 0:
                    path = astar_clearance(
                        occ_inf, start=(sy, sx), goal=(gy, gx), diag=diag, dist=dist,
                        clear_bias=clear_bias, min_clearance_px=routing_clearance
                    )
                    algo_name = "Skeleton→Clearance" if len(path) > 0 else "Skeleton"
            else:  # Clearance-Based
                path = astar_clearance(
                    occ_inf, start=(sy, sx), goal=(gy, gx), diag=diag, dist=dist,
                    clear_bias=clear_bias, min_clearance_px=routing_clearance
                )
                algo_name = "Clearance"

            # Add debug info if enabled
            if show_debug:
                max_dist = dist.max()
                avg_dist = dist[dist > 0].mean() if (dist > 0).any() else 0
                algo_name += f" (routing_clear={routing_clearance}, bias={clear_bias:.1f}) | max_dist={max_dist:.1f}, avg={avg_dist:.1f}"

            # Apply corner optimization if enabled
            if optimize_path and len(path) > 2:
                original_length = len(path)
                path = optimize_corners(path, occ_inf, lookahead_distance=lookahead_dist, safety_margin=safety_margin)
                optimized_length = len(path)
                if optimized_length < original_length:
                    algo_name += f" (safe-optimized {original_length}→{optimized_length})"

            ok = len(path) > 0
            msg = f"{algo_name}: {len(path)} points" if ok else f"❌ No path found with {algo_name} — try different algorithm or points."
else:
    path = coverage_serpentine(occ_inf, step=int(serp_step))
    ok = len(path) > 1
    msg = f"Coverage: {len(path)} waypoints (step={serp_step})" if ok else "No coverage waypoints."

# ==================== DEBUG VISUALIZATIONS ====================
if show_debug:
    # Show the difference between original and inflated occupancy if inflate_px > 0
    if inflate_px > 0:
        st.subheader("🔧 DEBUG: Obstacle Inflation Effect")
        # Side-by-side comparison
        col1, col2 = st.columns(2)
        with col1:
            st.caption("Original Occupancy")
            vis_orig = (255 - occ * 255).astype(np.uint8)
            fig_orig = go.Figure()
            fig_orig.add_trace(go.Image(z=vis_orig))
            fig_orig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
            fig_orig.update_layout(height=300, margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig_orig, use_container_width=True)
        with col2:
            st.caption(f"After {inflate_px}px Inflation")
            vis_inf = (255 - occ_inf * 255).astype(np.uint8)
            fig_inf = go.Figure()
            fig_inf.add_trace(go.Image(z=vis_inf))
            fig_inf.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
            fig_inf.update_layout(height=300, margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig_inf, use_container_width=True)

    # Show distance transform visualization
    st.subheader("🔧 DEBUG: Distance Transform (Clearance Map)")
    st.caption(f"Distance transform computed on inflated grid. Max distance: {dist.max():.1f}px")
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Heatmap(
        z=dist, colorscale='Viridis', showscale=True, colorbar=dict(title="Distance (px)")
    ))
    fig_dist.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    fig_dist.update_layout(
        title=f"Distance Transform (routing_clearance={routing_clearance}px threshold)",
        height=400, margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # Areas meeting routing clearance
    st.subheader("🔧 DEBUG: Areas Meeting Routing Clearance")
    clearance_mask = (dist >= routing_clearance).astype(np.uint8)
    valid_area_pct = (clearance_mask.sum() / clearance_mask.size) * 100
    st.write(f"Areas with ≥{routing_clearance}px clearance: {valid_area_pct:.1f}% of total area")
    fig_clear = go.Figure()
    fig_clear.add_trace(go.Heatmap(
        z=clearance_mask,
        colorscale=[[0, 'red'], [1, 'green']],
        showscale=True,
        colorbar=dict(title="Meets Clearance", tickvals=[0, 1], ticktext=["No", "Yes"])
    ))
    fig_clear.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    fig_clear.update_layout(
        title=f"Green = ≥{routing_clearance}px clearance, Red = <{routing_clearance}px",
        height=400, margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_clear, use_container_width=True)

    # Optional: skeleton visualization for skeleton-based algorithms
    if pathfinding_method in ["Centerline-First (Hybrid)", "Skeleton Only"]:
        st.subheader("🔧 DEBUG: Centerline Skeleton")
        from planner import centerline_skeleton
        skeleton_clearance = max(routing_clearance, int(serp_step / 2))
        skel = centerline_skeleton(occ_inf, min_clearance_px=skeleton_clearance)
        skeleton_pct = (skel.sum() / skel.size) * 100
        st.write(f"Skeleton coverage with {skeleton_clearance}px clearance (influenced by {serp_step}px coverage step): {skeleton_pct:.1f}% of total area")
        fig_skel = go.Figure()
        fig_skel.add_trace(go.Heatmap(
            z=skel, colorscale=[[0, 'black'], [1, 'yellow']], showscale=True,
            colorbar=dict(title="Skeleton", tickvals=[0, 1], ticktext=["No", "Yes"])
        ))
        fig_skel.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
        fig_skel.update_layout(
            title=f"Yellow = Available skeleton with {skeleton_clearance}px clearance (routing: {routing_clearance}px + coverage influence: {int(serp_step / 2)}px)",
            height=400, margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_skel, use_container_width=True)

## ==================== Plotly visualization: on OCCUPANCY (smooth client-side animation) ====================
## ==================== Plotly visualization: on OCCUPANCY (smooth + controllable speed) ====================
if ok and len(path) > 1:
    ys, xs = map(np.array, zip(*path))  # path = [(y,x), ...]

    # Animation controls
    col1, col2 = st.columns(2)
    with col1:
        points_per_sec = st.slider("🎬 Animation speed (points/sec)", 1, 200, 20, 1)
    with col2:
        fps = st.slider("🕒 Frame rate (fps)", 5, 60, 30, 1)
    smooth_interpolation = st.checkbox("✨ Smooth interpolation", value=True)

    def create_smooth_path(xs, ys, interp=3):
        if not smooth_interpolation or len(xs) < 3:
            return xs, ys
        sx, sy = [], []
        for i in range(len(xs) - 1):
            x1, y1 = xs[i], ys[i]
            x2, y2 = xs[i+1], ys[i+1]
            sx.append(x1); sy.append(y1)
            for j in range(1, interp):
                t = j / interp
                t = t*t*(3 - 2*t)  # smoothstep
                sx.append(x1 + t*(x2 - x1))
                sy.append(y1 + t*(y2 - y1))
        sx.append(xs[-1]); sy.append(ys[-1])
        return np.array(sx), np.array(sy)

    smooth_xs, smooth_ys = create_smooth_path(xs, ys, interp=3)

    # Keep payload small
    MAX_POINTS = 5000
    decim = max(1, int(np.ceil(len(smooth_xs) / MAX_POINTS)))
    smooth_xs = smooth_xs[::decim]
    smooth_ys = smooth_ys[::decim]

    # ----- FRAME LOGIC: fixed FPS; advance N points per frame -----
    points_per_frame = max(1, int(np.floor(points_per_sec / float(fps))))
    frame_ms = max(1, int(1000 / float(fps)))

    frame_indices = list(range(2, len(smooth_xs) + 1, points_per_frame))

    # Optional global cap to avoid huge payloads
    MAX_FRAMES = 2000
    if len(frame_indices) > MAX_FRAMES:
        step_up = int(np.ceil(len(frame_indices) / MAX_FRAMES))
        frame_indices = frame_indices[::step_up]

    H, W = vis.shape
    fig_live = go.Figure()

    # Background image once
    fig_live.add_layout_image(
        dict(
            source=Image.fromarray(vis),
            xref="x", yref="y", x=0, y=H, sizex=W, sizey=H, layer="below"
        )
    )

    # Start / Goal
    if start_yx:
        fig_live.add_trace(go.Scatter(
            x=[start_yx[1]], y=[start_yx[0]], mode="markers", name="Start",
            marker=dict(size=12, color='green')
        ))
    if goal_yx:
        fig_live.add_trace(go.Scatter(
            x=[goal_yx[1]], y=[goal_yx[0]], mode="markers", name="Goal",
            marker=dict(size=12, color='red')
        ))

    # Path trace (updated by frames)
    fig_live.add_trace(go.Scatter(
        x=[smooth_xs[0]], y=[smooth_ys[0]], mode="lines", name="Path",
        line=dict(width=4, color='blue', shape='spline' if smooth_interpolation else 'linear')
    ))
    path_trace_idx = len(fig_live.data) - 1

    # Build frames (small, fixed advance per frame)
    frames = []
    for k in frame_indices:
        frames.append(go.Frame(
            data=[go.Scatter(x=smooth_xs[:k], y=smooth_ys[:k])],
            traces=[path_trace_idx],
            name=str(k)
        ))
    fig_live.frames = frames

    fig_live.update_xaxes(range=[-0.5, W - 0.5])
    fig_live.update_yaxes(range=[H - 0.5, -0.5], scaleanchor="x", scaleratio=1)

    seq = [f.name for f in frames]
    fig_live.update_layout(
        title=msg,
        height=760, margin=dict(l=0, r=0, t=40, b=0),
        dragmode="pan",
        updatemenus=[dict(
            type="buttons", showactive=False,
            buttons=[
                dict(label="▶ Play", method="animate",
                     args=[seq, {"frame": {"duration": frame_ms, "redraw": False},
                                 "fromcurrent": True, "transition": {"duration": 0}}]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], {"frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate", "transition": {"duration": 0}}])
            ]
        )],
        sliders=[dict(
            steps=[dict(method="animate",
                        args=[[f.name], {"mode": "immediate",
                                         "frame": {"duration": 0, "redraw": False},
                                         "transition": {"duration": 0}}],
                        label=f.name) for f in frames],
            x=0.05, y=-0.05, len=0.9
        )] if frames else []
    )

    st.plotly_chart(fig_live, use_container_width=True)
else:
    # static fallback (unchanged)
    fig = go.Figure()
    fig.add_trace(go.Image(z=vis))
    fig.update_xaxes(range=[-0.5, vis.shape[1]-0.5])
    fig.update_yaxes(range=[vis.shape[0]-0.5, -0.5], scaleanchor="x", scaleratio=1)
    fig.update_layout(title=msg, height=760, margin=dict(l=0, r=0, t=40, b=0), dragmode="pan")
    st.plotly_chart(fig, use_container_width=True)






# ==================== Plotly visualization: on ORIGINAL MAP (dashed path) ====================
if ok and len(path) > 1:
    # Map grid coords (y,x) -> original image coords (Y,X)
    ys, xs = zip(*path)
    xs_orig = [int(x * downscale + border_crop) for x in xs]
    ys_orig = [int(y * downscale + border_crop) for y in ys]

    fig2 = go.Figure()
    fig2.add_trace(go.Image(z=np.array(orig_img_pil)))
    fig2.add_trace(go.Scatter(
        x=xs_orig, y=ys_orig, mode="lines", name="Path (original)", line=dict(width=4, dash="dash")
    ))
    fig2.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    fig2.update_layout(title="Path over ORIGINAL map", height=760, margin=dict(l=0, r=0, t=40, b=0), dragmode="pan")
    st.plotly_chart(fig2, use_container_width=True)

# ==================== Downloads ====================
if ok and len(path) > 1:
    # CSV
    csv_io = io.StringIO()
    cw = csv.writer(csv_io); cw.writerow(["y", "x"]); cw.writerows(path)
    st.download_button("Download path CSV", csv_io.getvalue(), "path.csv", "text/csv")

    # PNG overlay over processed occupancy
    overlay = vis_rgb.copy()
    for (y, x) in path:
        if 0 <= y < H and 0 <= x < W:
            overlay[y, x] = (255, 0, 0)
    img_buf = io.BytesIO()
    Image.fromarray(overlay).save(img_buf, format="PNG")
    st.download_button("Download path PNG (occupancy)", img_buf.getvalue(), "path_overlay_occupancy.png", "image/png")

    # PNG overlay over ORIGINAL image with dashed line
    def draw_dashed_polyline(pil_img, xs, ys, dash_len=10, gap_len=8, width=4, color=(255, 0, 0)):
        draw = ImageDraw.Draw(pil_img)
        for i in range(len(xs) - 1):
            x0, y0 = xs[i], ys[i]
            x1, y1 = xs[i+1], ys[i+1]
            dx, dy = x1 - x0, y1 - y0
            seg_len = max(1, int(math.hypot(dx, dy)))
            if seg_len == 0:
                continue
            ux, uy = dx / seg_len, dy / seg_len
            t = 0
            while t < seg_len:
                t_end = min(seg_len, t + dash_len)
                sx0 = int(round(x0 + ux * t))
                sy0 = int(round(y0 + uy * t))
                sx1 = int(round(x0 + ux * t_end))
                sy1 = int(round(y0 + uy * t_end))
                draw.line([(sx0, sy0), (sx1, sy1)], fill=color, width=width)
                t = t_end + gap_len

    orig_overlay = orig_img_pil.copy()
    draw_dashed_polyline(orig_overlay, xs_orig, ys_orig, dash_len=12, gap_len=10, width=4, color=(255, 0, 0))
    buf2 = io.BytesIO()
    orig_overlay.save(buf2, format="PNG")
    st.download_button("Download path PNG (original map, dashed)", buf2.getvalue(), "path_overlay_original.png", "image/png")

    # SVG (path over current occupancy raster grid)
    # ==================== SVG DOWNLOAD (vector walls if available + path + markers) ====================
if ok and len(path) > 1:
    dwg = svgwrite.Drawing(size=(W, H), viewBox=f"0 0 {W} {H}")
    dwg.set_desc(title="Path exported from Floor Robot Planner")


    # If vectorized walls (svg_text) are available from earlier, embed them;
    # otherwise give a white background so the path is visible.
# If vectorized walls (svg_text) are available, embed them; otherwise paint a white background
from svgwrite.mixins import Raw


if svg_text and str(svg_text).strip():
    walls_group = svgwrite.container.Group()
    walls_group.add(Raw(svg_text))  # embed the raw SVG markup
    dwg.add(walls_group)
else:
    dwg.add(dwg.rect(insert=(0, 0), size=(W, H), fill="white"))


    # Path polyline (red, dashed)
    path_points = [(int(x), int(y)) for (y, x) in path]
    if len(path_points) >= 2:
        pl = dwg.polyline(points=path_points, stroke="red", fill="none", stroke_width=2)
        pl.update({'style': "stroke-dasharray:6,6"})
        dwg.add(pl)

    # Start & Goal markers
    if start_yx:
        dwg.add(dwg.circle(center=(int(start_yx[1]), int(start_yx[0])), r=4, fill="green"))
    if goal_yx:
        dwg.add(dwg.circle(center=(int(goal_yx[1]), int(goal_yx[0])), r=4, fill="red"))

    svg_out = dwg.tostring()
    st.download_button("Download path SVG", svg_out, "path.svg", "image/svg+xml")
