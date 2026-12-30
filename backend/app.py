import io, os, tempfile, zipfile

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

st.set_page_config(page_title="AgroVision", page_icon="🌱", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
COUNT_MODEL = os.path.join(HERE, "count.pt")
DISEASE_MODEL = os.path.join(HERE, "disease.pt")

if not os.path.exists(COUNT_MODEL):
    st.error("Put count.pt in the same folder as app.py")
    st.stop()

# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Configuration Settings")
    st.selectbox("Model Weights", ["Best Sunflower Model"])
    gpu = torch.cuda.is_available()
    device = st.selectbox("Inference Device", ["GPU (CUDA)", "CPU"] if gpu else ["CPU"])
    if gpu:
        st.success("NVIDIA GPU Detected")
    else:
        st.info("No NVIDIA GPU, using CPU")
    conf = st.slider("Confidence Threshold", 0.05, 0.95, 0.70, 0.05)
    iou = st.slider("IOU Tracker Threshold", 0.05, 0.95, 0.50, 0.05)
    names = YOLO(COUNT_MODEL).names
    classes = st.multiselect("Allowed Tracking Classes", list(names.values()),
                             default=list(names.values()))
    if st.button("🧹 Clear Saved Crops & Cache"):
        st.session_state.clear()
        st.cache_data.clear()

device_id = 0 if device.startswith("GPU") else "cpu"


def crop_of(frame, box):
    x1, y1, x2, y2 = [max(0, int(v)) for v in box]
    return frame[y1:y2, x1:x2].copy()


def detect(path, is_video, progress):
    model = YOLO(COUNT_MODEL)  # fresh model, so IDs restart each time
    ids = [i for i, n in model.names.items() if n in classes]
    opts = dict(conf=conf, iou=iou, classes=ids, device=device_id, max_det=2000)

    if not is_video:
        r = model(path, **opts)[0]
        found = [(crop_of(r.orig_img, b), model.names[int(c)])
                 for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())]
        return [f for f in found if f[0].size]

    cap = cv2.VideoCapture(path)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    best, seen = {}, {}
    frames = model.track(path, stream=True, persist=True,
                         tracker="bytetrack.yaml", **opts)
    for n, r in enumerate(frames, 1):
        progress.progress(min(n / total, 1.0), text=f"Tracking frame {n} of {total}")
        if r.boxes.id is None:
            continue
        for box, tid, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                  r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            seen[tid] = seen.get(tid, 0) + 1
            score = c * (box[2] - box[0]) * (box[3] - box[1])
            if score > best.get(tid, (0,))[0]:
                crop = crop_of(r.orig_img, box)
                if crop.size:
                    best[tid] = (score, crop, model.names[int(k)])
    # ignore IDs that only flicker for a few frames
    return [(best[i][1], best[i][2]) for i in sorted(best) if seen[i] >= 5]


# ---------- main page ----------
st.markdown("# 🌱 :orange[AgroVision]")
st.caption("Unified AI-powered Field Crop Object Tracking & Harvester Dashboard")
upload_tab, results_tab, gallery_tab, leaf_tab = st.tabs(
    ["📤 Upload & Track", "📊 Results Dashboard",
     "🖼️ Harvested Crop Snapshot Gallery", "🍂 Leaf Disease Diagnoser"])

with upload_tab:
    st.subheader("Upload Sunflower Field Video")
    file = st.file_uploader("Choose a video file...",
                            type=["mp4", "avi", "mov", "jpg", "jpeg", "png"])
    if file:
        ext = os.path.splitext(file.name)[1].lower()
        is_video = ext in (".mp4", ".avi", ".mov")
        if is_video:
            st.video(file)
        else:
            st.image(file, width=600)
        if st.button("▶️ Start Tracking", type="primary", disabled=not classes):
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(file.getvalue())
            progress = st.progress(0.0, text="Starting...")
            try:
                st.session_state.flowers = detect(tmp.name, is_video, progress)
            finally:
                os.remove(tmp.name)
            progress.progress(1.0, text="Done")
            st.success("Finished. Open the Results Dashboard and Gallery tabs.")

flowers = st.session_state.get("flowers")

with results_tab:
    if flowers is None:
        st.info("Upload a file and click Start Tracking.")
    else:
        labels = [label for _, label in flowers]
        cols = st.columns(len(names) + 1)
        cols[0].metric("Total Sunflowers", len(flowers))
        for col, name in zip(cols[1:], names.values()):
            col.metric(name, labels.count(name))
        rows = "id,class\n" + "".join(
            f"SF-{i:03d},{label}\n" for i, label in enumerate(labels, 1))
        st.download_button("Download report (CSV)", rows, "sunflowers.csv")

with gallery_tab:
    if not flowers:
        st.info("No snapshots yet.")
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for i, (crop, _) in enumerate(flowers, 1):
                z.writestr(f"SF-{i:03d}.jpg", cv2.imencode(".jpg", crop)[1].tobytes())
        st.download_button("Download all snapshots (ZIP)", buf.getvalue(), "snapshots.zip")
        cols = st.columns(6)
        for i, (crop, label) in enumerate(flowers):
            cols[i % 6].image(cv2.resize(crop, (160, 160)), channels="BGR",
                              caption=f"SF-{i + 1:03d} ({label})")

with leaf_tab:
    st.subheader("Leaf Disease Diagnoser")
    leaf = st.file_uploader("Choose a leaf photo...", type=["jpg", "jpeg", "png"])
    if not os.path.exists(DISEASE_MODEL):
        st.warning("Train the disease model and put disease.pt next to app.py")
    elif leaf:
        img = cv2.imdecode(np.frombuffer(leaf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        r = YOLO(DISEASE_MODEL)(img, device=device_id)[0]
        st.image(img, channels="BGR", width=350)
        st.success(f"{r.names[r.probs.top1]} ({float(r.probs.top1conf):.0%} confidence)")
