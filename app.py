import streamlit as st
import cv2
import numpy as np

# Set up clean web page titles
st.set_page_config(page_title="Geometric Grammar Spatial Workstation", layout="wide")
st.title("📐 Geometric Grammar Spatial Workstation")
st.markdown("Deconstruct multi-scale layouts into structured vector metrics in real time.")

# Create clean side-by-side columns
col1, col2 = st.columns(2)

with col1:
    st.header("⚙️ Parametric Filters")
    uploaded_file = st.file_uploader("Upload Input Layout Matrix Image", type=["png", "jpg", "jpeg"])
    
    t_low = st.slider("Lower Edge Sensitivity Cutoff", min_value=10, max_value=200, value=50, step=5)
    t_high = st.slider("Upper Edge Sensitivity Cutoff", min_value=100, max_value=400, value=150, step=5)
    
    show_origin = st.checkbox("Render Master Origin Node", value=True)
    show_paths = st.checkbox("Render Path Trajectories", value=True)
    show_boundaries = st.checkbox("Render Layout Boundaries", value=True)
    
    scan_triggered = st.button("Initiate Spatial Scan", type="primary")

with col2:
    st.header("📊 Analytical Workspace Monitor")
    
    if uploaded_file is not None and scan_triggered:
        try:
            # Read incoming file asset into numpy image arrays
            file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            gray_ops = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = gray_ops.shape

            # Isolate layout structural edges
            edges = cv2.Canny(gray_ops, int(t_low), int(t_high))
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid = [c for c in contours if cv2.contourArea(c) > 15]

            out = img.copy()

            # Calculate master moments anchor coordinates
            M = cv2.moments(edges)
            cX, cY = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])) if M["m00"] != 0 else (w // 2, h // 2)
            
            if show_origin:
                cv2.circle(out, (cX, cY), 15, (0, 0, 255), -1)
                cv2.line(out, (cX - 30, cY), (cX + 30, cY), (0, 0, 255), 3)
                cv2.line(out, (cX, cY - 30), (cX, cY + 30), (0, 0, 255), 3)

            # Framework containment mapping
            macro_boundaries = 0
            for c in valid:
                bx, by, bw, bh = cv2.boundingRect(c)
                if bw > w * 0.05 or bh > h * 0.05:
                    if show_boundaries:
                        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (255, 0, 0), 2)
                    macro_boundaries += 1
                if show_boundaries:
                    cv2.drawContours(out, [c], -1, (0, 255, 0), 1)

            # Trajectory tracking vector flows
            if len(valid) > 0:
                sample_contours = valid[::max(1, len(valid) // 12)]
            else:
                sample_contours = []
                
            if show_paths:
                for c in sample_contours:
                    c_M = cv2.moments(c)
                    if c_M["m00"] != 0:
                        pX, pY = int(c_M["m10"] / c_M["m00"]), int(c_M["m01"] / c_M["m00"])
                        cv2.arrowedLine(out, (cX, cY), (pX, pY), (255, 255, 0), 2, tipLength=0.12)

            # High precision spatial framework calculations
            total_area = float(h * w)
            structure_area = float(sum(cv2.contourArea(c) for c in valid))
            density = round(structure_area / total_area, 4) if total_area > 0 else 0.0

            mid = w // 2
            left_side = gray_ops[:, :mid]
            right_side = gray_ops[:, mid:mid+left_side.shape[1]]
            left_mean = float(np.mean(left_side)) if left_side.size > 0 else 0.0
            right_mean = float(np.mean(cv2.flip(right_side, 1))) if right_side.size > 0 else 0.0
            max_val = max(left_mean, right_mean)
            symmetry = round(min(left_mean, right_mean) / max_val, 4) if max_val > 0 else 1.0

            # Render updated image asset
            out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            st.image(out_rgb, caption="Visual Geometric Map Output", use_container_width=True)
            
            # Print Markdown statistical reports
            st.markdown("### 📊 Mapped Metrics Metrics")
            st.info(f"**Anchor Coordinates:** `{cX}X, {cY}Y`")
            st.success(f"**Spatial Density Value:** `{density}`")
            st.metric(label="Global Symmetry Alignment", value=f"{symmetry * 100:.2f}%")
            st.write(f"* **Macro Data Fields Enclosed:** `{macro_boundaries}` modules")
            st.write(f"* **Micro Element Boundaries:** `{len(valid)}` parsed fragments")

        except Exception as e:
            st.error(f"System Parsing Error: {str(e)}")
    else:
        st.info("Awaiting image input. Upload a matrix layout sheet and click 'Initiate Spatial Scan' to populate metrics.")
