import gradio as gr
import cv2
import numpy as np
import pandas as pd

def advanced_spatial_parsing(img, threshold_low, threshold_high, show_origin, show_paths, show_boundaries, override_origin, analysis_mode, click_data=None):
    if img is None:
        return None, "### ⚠️ System Status: Awaiting valid image layout input.", gr.update(value=None), 0, 0

    try:
        img = np.asarray(img)
        if img.size == 0:
            return None, "### ⚠️ System Status: Empty image matrix detected.", gr.update(value=None), 0, 0
            
        if len(img.shape) == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        gray_ops = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        h, w = gray_ops.shape

        edges = cv2.Canny(gray_ops, int(threshold_low), int(threshold_high))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) > 15]

        out = img.copy()

        if override_origin and click_data is not None and hasattr(click_data, "index"):
            coords = click_data.index
            cX, cY = int(coords[0]), int(coords[1])
            origin_status = f"INTERACTIVE CLICK OVERRIDE ({cX}X, {cY}Y)"
        else:
            M = cv2.moments(edges)
            cX, cY = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])) if M["m00"] != 0 else (w // 2, h // 2)
            origin_status = "AUTOMATED GEOMETRIC CENTROLLER"
        
        cX, cY = max(0, min(cX, w - 1)), max(0, min(cY, h - 1))

        if show_origin:
            cv2.circle(out, (cX, cY), 15, (255, 0, 0), -1)
            cv2.line(out, (cX - 30, cY), (cX + 30, cY), (255, 0, 0), 3)
            cv2.line(out, (cX, cY - 30), (cX, cY + 30), (255, 0, 0), 3)

        macro_boundaries = 0
        for c in valid:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw > w * 0.05 or bh > h * 0.05:
                if show_boundaries:
                    cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
                macro_boundaries += 1
            if show_boundaries:
                cv2.drawContours(out, [c], -1, (0, 255, 0), 1)

        macro_boundaries = len(valid) if macro_boundaries == 0 else macro_boundaries

        track_limit = 24 if analysis_mode == "Deep-Granularity Matrix Scan" else 12
        if len(valid) > 0:
            sample_contours = valid[::max(1, len(valid) // track_limit)]
        else:
            sample_contours = []
        
        if show_paths:
            for c in sample_contours:
                c_M = cv2.moments(c)
                if c_M["m00"] != 0:
                    pX, pY = int(c_M["m10"] / c_M["m00"]), int(c_M["m01"] / c_M["m00"])
                    cv2.arrowedLine(out, (cX, cY), (pX, pY), (255, 255, 0), 2, tipLength=0.12)

        total_area = float(h * w)
        structure_area = float(sum(cv2.contourArea(c) for c in valid))
        density = round(structure_area / total_area, 4) if total_area > 0 else 0.0

        mid = w // 2
        left_side = gray_ops[:, :mid]
        right_side = gray_ops[:, mid : mid + left_side.shape[1]]
        
        left_mean = float(np.mean(left_side)) if left_side.size > 0 else 0.0
        right_mean = float(np.mean(cv2.flip(right_side, 1))) if right_side.size > 0 else 0.0
        max_val = max(left_mean, right_mean)
        symmetry = round(min(left_mean, right_mean) / max_val, 4) if max_val > 0 else 1.0

        if symmetry >= 0.95:
            classification = "INTENTIONAL SYMBOLIC SYSTEM (Human Engineered Architecture)"
        elif 0.85 <= symmetry < 0.95:
            classification = "FUNCTIONAL LOGIC MATRIX / HIGH-EFFICIENCY BIOLOGY"
        else:
            classification = "ORGANIC GEOMETRIC GEOGRAPHY (Natural Non-Intentional Form)"

        report = (
            f"### 📐 SPATIAL SYNTAX METRICS EXPLORER (v5.5 - Live Studio)\n\n"
            f"**CORE SYSTEM CLASSIFICATION:** `{classification}`\n\n"
            f"--- \n\n"
            f"#### 🔴 FOUNDATIONAL ORIGIN ANALYSIS\n"
            f"* **Anchor Coordinates:** `{cX}X, {cY}Y` | **Status:** `{origin_status}`\n"
            f"* **Spatial Density Value:** `{density}` (Ratio of mapped structure to background matrix)\n\n"
            f"#### ➔ STRUCTURAL PATH ARCS\n"
            f"* **Active Flow Vectors:** `{len(sample_contours)}` Directional Tracks Rendered\n"
            f"* **Global Symmetry Alignment:** `{symmetry}`\n\n"
            f"#### ◯ CONTAINMENT BOUNDARIES\n"
            f"* **Macro Data Fields Isolated (Blue):** `{macro_boundaries}` Functional Enclosures\n"
            f"* **Micro Element Boundaries (Green):** `{len(valid)}` Total segments parsed."
        )

        csv_name = "geometric_grammar_export.csv"
        pd.DataFrame([{
            "Origin_Coordinates": f"{cX}X_{cY}Y", "Origin_Type": origin_status,
            "Spatial_Density": density, "Symmetry_Balance": symmetry,
            "Macro_Boundaries": macro_boundaries, "Micro_Elements": len(valid),
            "System_Classification": classification
        }]).to_csv(csv_name, index=False)

        return out, report, csv_name, cX, cY

    except Exception as e:
        return None, f"### ⚠️ System Interruption Exception:\n`{str(e)}`", gr.update(value=None), 0, 0

with gr.Blocks(theme=gr.themes.Default(primary_hue="blue", secondary_hue="indigo")) as demo:
    gr.Markdown("# 📐 Geometric Grammar Spatial Workstation (v5.5 Live Studio)")
    gr.Markdown(
        "Deconstruct multi-scale layouts into pre-linguistic data dimensions in real time. "
        "Adjust edge parameters or activate manual override and **click directly on the image map** to reset the tracking anchor point instantly."
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_file = gr.Image(label="Input Layout Matrix (Click to set Manual Anchor)", type="numpy")
            
            with gr.Accordion("⚙️ Edge Detection Bounds (Live Update)", open=True):
                t_low = gr.Slider(minimum=10, maximum=200, value=50, step=5, label="Lower Edge Bound Sensitivity")
                t_high = gr.Slider(minimum=100, maximum=400, value=150, step=5, label="Upper Edge Bound Sensitivity")
                
            with gr.Accordion("🔬 Core Structural Processing Profiles", open=True):
                analysis_mode = gr.Radio(choices=["Standard Metric Layout", "Deep-Granularity Matrix Scan"], value="Standard Metric Layout", label="Vector Tracking Density Profile")
                layer_origin = gr.Checkbox(value=True, label="Render 🔴 Foundational Origin")
                layer_paths = gr.Checkbox(value=True, label="Render ➔ Path Vectors")
                layer_boundaries = gr.Checkbox(value=True, label="Render ◯ Containment Boundaries")
                
            with gr.Accordion("📍 Click Coordinate Tracker", open=True):
                override_origin = gr.Checkbox(value=False, label="Activate Interactive Click Overrides")
                live_x = gr.Number(label="Active Target Anchor X Position", interactive=False)
                live_y = gr.Number(label="Active Target Anchor Y Position", interactive=False)

        with gr.Column(scale=1):
            output_file = gr.Image(label="Visual Geometric Map")
            output_report = gr.Markdown(value="*Populate workstation metrics by uploading an image matrix and initiating the scan process.*")
            download_sheet = gr.File(label="Download Verified Analytical Data Sheet (.CSV)")

    inputs_list = [input_file, t_low, t_high, layer_origin, layer_paths, layer_boundaries, override_origin, analysis_mode]
    outputs_list = [output_file, output_report, download_sheet, live_x, live_y]

    for control in inputs_list[1:]:
        control.change(fn=advanced_spatial_parsing, inputs=inputs_list, outputs=outputs_list, queue=False)

    input_file.change(fn=advanced_spatial_parsing, inputs=inputs_list, outputs=outputs_list, queue=False)
    input_file.select(fn=advanced_spatial_parsing, inputs=inputs_list, outputs=outputs_list, queue=False)

if __name__ == "__main__":
    demo.launch()
