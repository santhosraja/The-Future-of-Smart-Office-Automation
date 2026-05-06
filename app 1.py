import streamlit as st
import cv2
import pandas as pd
import numpy as np
import time
import os

# --- CRITICAL FIX: Set Env variables before importing AI libraries ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Fix for TensorFlow 2.16+ ValueError

import threading
import warnings
import logging
from datetime import datetime
import plotly.express as px
from PIL import Image

# Try to import advanced AI and UI libraries safely
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception:
    HAS_YOLO = False

try:
    from streamlit_option_menu import option_menu
    HAS_OPTION_MENU = True
except Exception:
    HAS_OPTION_MENU = False

try:
    from deepface import DeepFace
    HAS_DEEPFACE = True
except Exception as e: # Catches ValueError from tf-keras missing
    print(f"DeepFace disabled due to error: {e}")
    HAS_DEEPFACE = False

try:
    import altair as alt
    HAS_ALTAIR = True
except Exception:
    HAS_ALTAIR = False

try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx
except Exception:
    add_script_run_ctx = lambda x: x  # Fallback

# =====================================================
# CONFIGURATION & CONSTANTS
# =====================================================
warnings.filterwarnings("ignore")
logging.getLogger("streamlit.runtime.scriptrunner.script_runner").setLevel(logging.ERROR)

RTSP_URL_TEMPLATE = "rtsp://{username}:{password}@{ip}:554/Streaming/Channels/{channel}"

# Basic Camera Configs
CAM_CONFIG = {
    "lab_101": {"username": "admin", "password": "Dyics@it2024", "ip": "131.131.50.6", "channel": "101"},
    "classroom_102": {"username": "admin", "password": "Dyics@it2024", "ip": "131.131.50.6", "channel": "102"},
    "classroom_701": {"username": "admin", "password": "Itdept2021@", "ip": "131.131.50.2", "channel": "701"},
    "bus_gate": {"username": "admin", "password": "Dyics@it2024", "ip": "131.131.50.6", "channel": "103"}
}

# Roaming Detection / Multi-DVR Configs
KNOWN_DIR, UNKNOWN_DIR = "known_faces", "unknown_faces"
LOG_FILE = "attendance_log.csv"
PERSON_DB_FILE = "person_database.csv"
FRAME_W, FRAME_H = 640, 360

os.makedirs(KNOWN_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)
os.makedirs(os.path.join(KNOWN_DIR, "students"), exist_ok=True)
os.makedirs(os.path.join(KNOWN_DIR, "staff"), exist_ok=True)

DVR_CONFIGS = {
    "Main Entrance DVR": {"ip": "131.131.50.4", "username": "admin", "password": "Itdept2021@", "port": "554"},
    "Classroom DVR": {"ip": "131.131.50.6", "username": "admin", "password": "Dyics@it2024", "port": "554"},
}
CAMERA_VIEWS = {
    "Main Entrance DVR": ["Entrance Gate", "Lobby", "Reception", "Parking Lot", "Hallway"],
    "Classroom DVR": ["Classroom A", "Classroom B", "Lab 1", "Lab 2"],
}
TOTAL_CHANNELS, MAX_CAMERAS = 8, 4

# =====================================================
# SESSION STATE INITIALIZATION
# =====================================================
default_state = {
    "bus_logs": [], "run_stream": False, "roam_run_stream": False,
    "latest_lab_101_count": 42, "latest_class_102_count": 15, "latest_class_701_count": 55, "lab_102_sim": 12,
    "lab_history": [], "class_history": [],
    "threads": [], "frames": {}, "counts": {}, "embeddings": [], "attendance_data": [],
    "total_counts": {"students": 0, "staff": 0, "unknown": 0, "total": 0},
    "camera_status": {}, "dvr_logins": DVR_CONFIGS.copy(),
    "unknown_captures": [], "last_unknown_save": {}, "person_database": [],
    "person_image_to_add": None, "detection_threshold": 0.60
}

for key, val in default_state.items():
    if key not in st.session_state:
        st.session_state[key] = val

# =====================================================
# ROAMING DETECTION: SHARED DATA & HELPERS
# =====================================================
class SharedData:
    def __init__(self):
        self.frames, self.counts, self.camera_status = {}, {}, {}
        self.unknown_captures = []
        self.lock = threading.Lock()

    def update(self, channel, frame=None, counts=None, status=None):
        with self.lock:
            if frame is not None: self.frames[channel] = frame
            if counts is not None: self.counts[channel] = counts
            if status is not None: self.camera_status[channel] = status
    
    def add_unknown_capture(self, filename, timestamp, location):
        with self.lock:
            self.unknown_captures = [uc for uc in self.unknown_captures if uc['filename'] != filename]
            self.unknown_captures.append({
                "filename": filename, "timestamp": timestamp, "location": location,
                "image_path": os.path.join(UNKNOWN_DIR, filename)
            })
            if len(self.unknown_captures) > 20:
                self.unknown_captures = self.unknown_captures[-20:]

shared_data = SharedData()

def load_person_database():
    if os.path.exists(PERSON_DB_FILE):
        try:
            return pd.read_csv(PERSON_DB_FILE).to_dict('records')
        except:
            return []
    return []

def save_person_database():
    if st.session_state.person_database:
        try:
            pd.DataFrame(st.session_state.person_database).to_csv(PERSON_DB_FILE, index=False)
        except Exception as e:
            st.error(f"Error saving database: {e}")

def add_person_to_database(name, category, designation, department, contact, email, images):
    try:
        person_dir = os.path.join(KNOWN_DIR, category, name)
        os.makedirs(person_dir, exist_ok=True)
        for i, img in enumerate(images):
            Image.open(img).save(os.path.join(person_dir, f"image_{i+1}.jpg"))
        
        person_data = {
            "name": name, "category": category, "designation": designation,
            "department": department, "contact": contact, "email": email,
            "images_count": len(images), "added_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        st.session_state.person_database = [p for p in st.session_state.person_database if p['name'] != name]
        st.session_state.person_database.append(person_data)
        save_person_database()
        st.session_state.embeddings = load_embeddings()
        return person_data
    except Exception as e:
        st.error(f"Error adding person: {e}")
        return None

def load_embeddings():
    data = []
    if not HAS_DEEPFACE: return data
    try:
        for cat in ["students", "staff"]:
            cdir = os.path.join(KNOWN_DIR, cat)
            if not os.path.exists(cdir): continue
            for person in os.listdir(cdir):
                pdir = os.path.join(cdir, person)
                if not os.path.isdir(pdir): continue
                images = [f for f in os.listdir(pdir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                for img in images[:3]:
                    try:
                        emb = DeepFace.represent(img_path=os.path.join(pdir, img), model_name="OpenFace", enforce_detection=False, detector_backend="opencv")
                        if emb and len(emb) > 0:
                            data.append((np.array(emb[0]["embedding"]), person, cat))
                    except: continue
        return data
    except: return []

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def save_unknown(crop, location):
    try:
        timestamp = datetime.now()
        filename = f"unknown_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
        if crop is None or crop.size == 0: return None
        current_time = time.time()
        if location in st.session_state.last_unknown_save and current_time - st.session_state.last_unknown_save[location] < 30:
            return None
        cv2.imwrite(os.path.join(UNKNOWN_DIR, filename), crop)
        st.session_state.last_unknown_save[location] = current_time
        shared_data.add_unknown_capture(filename, timestamp, location)
        return filename
    except: return None

def log_attendance(name, cat, loc):
    try:
        st.session_state.attendance_data.append({"timestamp": datetime.now(), "name": name, "category": cat, "camera_location": loc})
        pd.DataFrame(st.session_state.attendance_data).to_csv(LOG_FILE, index=False)
    except: pass

def get_rtsp_with_config(conf, ch):
    # Updated to 01 for main stream (e.g. channel 3 becomes 301) for better face detection quality
    return f"rtsp://{conf['username']}:{conf['password']}@{conf['ip']}:{conf['port']}/Streaming/Channels/{ch}01"

def process_camera(dvr_name, ch, conf, loc, embeddings, dvr_conf):
    try:
        cap = cv2.VideoCapture(get_rtsp_with_config(dvr_conf, ch))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 15)
        if not cap.isOpened():
            shared_data.update(ch, status="❌ Failed")
            return
        shared_data.update(ch, status="✅ Connected")

        frame_counter = 0
        yolo_model = YOLO("yolov8n.pt") if HAS_YOLO else None

        while st.session_state.roam_run_stream:
            ok, frame = cap.read()
            if not ok:
                time.sleep(1)
                continue
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            s_cnt, t_cnt, u_cnt = 0, 0, 0

            if yolo_model:
                results = yolo_model(frame, verbose=False, conf=conf)
                persons = [b for b in results[0].boxes if int(b.cls[0]) == 0]
                for b in persons:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    crop = frame[y1:y2, x1:x2]
                    if crop.shape[0] < 50 or crop.shape[1] < 50: continue
                    match, cat = None, None
                    if embeddings and HAS_DEEPFACE:
                        try:
                            emb_result = DeepFace.represent(img_path=crop, model_name="OpenFace", enforce_detection=False, detector_backend="opencv")
                            if emb_result:
                                emb = np.array(emb_result[0]["embedding"])
                                best_sim = -1
                                for e, n, c in embeddings:
                                    sim = cosine_similarity(e, emb)
                                    if sim > best_sim: best_sim, match, cat = sim, n, c
                                if best_sim < st.session_state.detection_threshold: cat, match = None, None
                        except: pass

                    if cat == "students":
                        color, label, s_cnt = (0,255,0), f"{match}", s_cnt + 1
                        if match not in st.session_state.last_unknown_save or time.time() - st.session_state.last_unknown_save.get(match, 0) > 300:
                            log_attendance(match, "student", loc)
                            st.session_state.last_unknown_save[match] = time.time()
                    elif cat == "staff":
                        color, label, t_cnt = (0,165,255), f"{match}", t_cnt + 1
                        if match not in st.session_state.last_unknown_save or time.time() - st.session_state.last_unknown_save.get(match, 0) > 300:
                            log_attendance(match, "staff", loc)
                            st.session_state.last_unknown_save[match] = time.time()
                    else:
                        color, label, u_cnt = (0,0,255), "Unknown", u_cnt + 1
                        if frame_counter % 10 == 0: save_unknown(crop, loc)

                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.putText(frame, f"S:{s_cnt} T:{t_cnt} U:{u_cnt}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            shared_data.update(ch, frame=frame, counts={"students": s_cnt, "staff": t_cnt, "unknown": u_cnt, "location": loc}, status="✅ Streaming")
            frame_counter += 1
            time.sleep(0.05)
            
        cap.release()
    except Exception as e:
        shared_data.update(ch, status=f"❌ Error: {str(e)}")

# =====================================================
# UI HELPERS & SMART CAMPUS FUNCTIONS
# =====================================================
def apply_custom_css():
    st.markdown("""
    <style>
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #11141A 0%, #1A2332 100%); border-right: 1px solid #2B3544; }
    [data-testid="stMetric"] { background-color: rgba(255, 255, 255, 0.03); border-radius: 12px; padding: 15px 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.2); border-left: 5px solid #00ff9d; transition: transform 0.3s ease; }
    [data-testid="stMetric"]:hover { transform: translateY(-5px); background-color: rgba(255, 255, 255, 0.06); }
    [data-testid="stImage"] img { max-height: 60vh !important; width: auto !important; max-width: 100%; margin: 0 auto; border-radius: 10px; object-fit: contain; }
    div.row-widget.stRadio > div > label { background: rgba(255,255,255,0.05); padding: 10px 15px; border-radius: 8px; margin-bottom: 5px; }
    div.row-widget.stRadio > div > label:hover { background: rgba(0, 255, 157, 0.1); border-color: #00ff9d; }
    div.row-widget.stRadio > div > label > div:first-child { display: none; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def get_person_detector():
    if HAS_YOLO: return YOLO("yolov8m.pt"), "yolo"
    else:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        return hog, "hog"

def stream_basic_video(channel_key, placeholder, metric_box, warning_box, conf_val, iou_val, offset_val, enable_face_rec=False, embeddings=None, mode="person"):
    url = RTSP_URL_TEMPLATE.format(**CAM_CONFIG[channel_key])
    detector, model_type = get_person_detector()
    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened(): return
    
    face_log_cooldown = {}
    
    while st.session_state.run_stream:
        for _ in range(2): cap.grab()
        ret, frame = cap.retrieve()
        if not ret: time.sleep(1); continue
        
        count = 0
        if model_type == "yolo":
            results = detector(frame, classes=[0], conf=conf_val, iou=iou_val, imgsz=1024, verbose=False)
            for box in [b for r in results for b in r.boxes]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = "Student"
                color = (0, 255, 157)
                
                if enable_face_rec and embeddings and HAS_DEEPFACE:
                    crop = frame[y1:y2, x1:x2]
                    if crop.shape[0] >= 50 and crop.shape[1] >= 50:
                        try:
                            emb_result = DeepFace.represent(img_path=crop, model_name="OpenFace", enforce_detection=False, detector_backend="opencv")
                            if emb_result:
                                emb = np.array(emb_result[0]["embedding"])
                                best_sim = -1
                                match = None
                                for e, n, c in embeddings:
                                    sim = cosine_similarity(e, emb)
                                    if sim > best_sim: best_sim, match, cat = sim, n, c
                                if best_sim >= st.session_state.detection_threshold:
                                    label = match
                                    color = (0, 255, 0) if cat == "students" else (0, 165, 255)
                                    
                                    current_time = time.time()
                                    if match not in face_log_cooldown or current_time - face_log_cooldown[match] > 300:
                                        log_attendance(match, cat, f"{channel_key} (Auto-Detect)")
                                        face_log_cooldown[match] = current_time
                        except: pass
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                count += 1
        
        final_count = max(0, count + offset_val)
        if channel_key == "lab_101": st.session_state.latest_lab_101_count = final_count
        elif channel_key == "classroom_102": st.session_state.latest_class_102_count = final_count
        elif channel_key == "classroom_701": st.session_state.latest_class_701_count = final_count
            
        placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
        metric_box.metric("Confirmed Count", final_count, delta=f"AI: {count}")
        time.sleep(0.01)

# =====================================================
# PAGE COMPONENTS
# =====================================================
def show_dashboard():
    st.header("🏫 Smart Campus Overview")
    
    # Calculate roaming students from shared memory
    with shared_data.lock:
        roaming_counts = shared_data.counts.copy()
    roaming_students = sum(v.get("students", 0) + v.get("unknown", 0) for v in roaming_counts.values())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lab 101 Occupancy", st.session_state.latest_lab_101_count, delta="Live")
    c2.metric("Class 102 Attendance", st.session_state.latest_class_102_count, delta="Live")
    c3.metric("Class 701 Attendance", st.session_state.latest_class_701_count, delta="Live")
    c4.metric("Roaming Students", roaming_students, delta="Active Tracking")

    st.divider()

    st.subheader("📊 Space Optimization & Venue Allocation")
    alloc_col1, alloc_col2 = st.columns(2)

    lab_capacity = 50
    class_capacity = 60

    lab_101_count = st.session_state.latest_lab_101_count
    lab_102_count = st.session_state.lab_102_sim
    class_102_count = st.session_state.latest_class_102_count
    class_701_count = st.session_state.latest_class_701_count

    with alloc_col1:
        st.markdown("### 🧪 Lab Status")
        st.progress(min(lab_101_count / lab_capacity, 1.0), text=f"Lab 101: {lab_101_count}/{lab_capacity} Occupied")
        st.progress(min(lab_102_count / lab_capacity, 1.0), text=f"Lab 102 (Sim): {lab_102_count}/{lab_capacity} Occupied")

        if lab_101_count > lab_102_count + 10:
            st.warning(f"⚠️ **Lab 101** is more occupied. Consider moving **{int((lab_101_count - lab_102_count)/2)} students** to Lab 102.")
        elif lab_102_count > lab_101_count + 10:
            st.warning(f"⚠️ **Lab 102** is more occupied. Consider moving **{int((lab_102_count - lab_101_count)/2)} students** to Lab 101.")
        else:
            st.success("✅ Lab distribution is perfectly balanced.")

    with alloc_col2:
        st.markdown("### 📚 Classroom Status")
        st.progress(min(class_102_count / class_capacity, 1.0), text=f"Class 102: {class_102_count}/{class_capacity} Occupied")
        st.progress(min(class_701_count / class_capacity, 1.0), text=f"Class 701: {class_701_count}/{class_capacity} Occupied")

        if class_102_count > class_701_count + 10:
            st.warning(f"⚠️ **Class 102** is more occupied. Consider shifting **{int((class_102_count - class_701_count)/2)} students** to Class 701.")
        elif class_701_count > class_102_count + 10:
            st.warning(f"⚠️ **Class 701** is more occupied. Consider shifting **{int((class_701_count - class_102_count)/2)} students** to Class 102.")
        else:
            st.success("✅ Classroom distribution is perfectly balanced.")

    st.divider()

    st.subheader("🚶 Roaming & Campus Movement")
    col_r1, col_r2 = st.columns([1, 2])
    with col_r1:
        st.metric("Total Roaming Detected", roaming_students)
        bus_in = len([b for b in st.session_state.bus_logs if b.get('Status') == 'IN'])
        st.metric("Buses Currently Inside", bus_in)
    with col_r2:
        if roaming_students > 20:
            st.error("🚨 **High Roaming Activity:** A large number of students are roaming outside classrooms/labs. Check corridor cameras.")
        elif roaming_students > 5:
            st.warning("⚠️ **Moderate Roaming:** Some students are moving through the halls.")
        else:
            st.success("✅ **Corridors Clear:** Very few or no students are roaming currently.")


def lab_management():
    st.header("🧪 Lab Utility Management")
    col_vid, col_stats = st.columns([2, 1])
    with col_stats:
        if st.button("Toggle Stream"): st.session_state.run_stream = not st.session_state.run_stream
        metric_box, warning_box = st.empty(), st.empty()
        with st.expander("⚙️ Manage Count & Recognition"):
            offset_val = st.number_input("Offset", -50, 50, 0)
            conf_val = st.slider("Confidence", 0.05, 0.80, 0.20)
            iou_val = st.slider("IoU", 0.10, 0.95, 0.60)
            enable_face_rec = st.checkbox("Enable Face Recognition (Heavy CPU)", value=False, key="lab_face")
    with col_vid:
        placeholder = st.empty()
    if st.session_state.run_stream: stream_basic_video("lab_101", placeholder, metric_box, warning_box, conf_val, iou_val, offset_val, enable_face_rec, st.session_state.embeddings)

def classroom_attendance():
    st.header("📚 Classroom Attendance")
    sel = st.selectbox("🎥 Camera", ["Classroom 102", "Classroom 701"])
    cam_key = "classroom_102" if sel == "Classroom 102" else "classroom_701"
    
    col_vid, col_stats = st.columns([2, 1])
    with col_stats:
        if st.button("Toggle Stream"): st.session_state.run_stream = not st.session_state.run_stream
        metric_box, warning_box = st.empty(), st.empty()
        with st.expander("⚙️ Manage Count & Recognition"):
            offset_val = st.number_input("Offset", -50, 50, 0)
            conf_val = st.slider("Confidence", 0.05, 0.80, 0.20)
            iou_val = st.slider("IoU", 0.10, 0.95, 0.60)
            enable_face_rec = st.checkbox("Enable Face Recognition (Heavy CPU)", value=False, key="class_face")
    with col_vid:
        placeholder = st.empty()
    if st.session_state.run_stream: stream_basic_video(cam_key, placeholder, metric_box, warning_box, conf_val, iou_val, offset_val, enable_face_rec, st.session_state.embeddings)

def dataset_training_page():
    st.header("⚙️ Settings & Face Dataset Training")
    st.info("Train the AI model with student and staff faces so they can be recognized in Lab, Class, and Roaming cameras.")
    
    tab1, tab2 = st.tabs(["➕ Add New Person", "📋 Database Overview"])
    
    with tab1:
        st.subheader("Add New Person to Recognition Database")
        name = st.text_input("Full Name")
        category = st.selectbox("Category", ["students", "staff"])
        imgs = st.file_uploader("Upload Face Images (Clear, well-lit)", type=["jpg", "png", "jpeg"], accept_multiple_files=True)
        if st.button("🚀 Train & Add to Database") and name and imgs:
            with st.spinner("Processing face embeddings..."):
                add_person_to_database(name, category, "", "", "", "", imgs)
            st.success(f"Successfully trained the model for {name}!")

    with tab2:
        st.subheader("Database Overview")
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("🔄 Refresh DB"): 
                st.session_state.person_database = load_person_database()
                st.session_state.embeddings = load_embeddings()
        with col2:
            st.write(f"**Total Trained Faces:** {len(st.session_state.person_database)} | **Total Embeddings:** {len(st.session_state.embeddings)}")
        st.dataframe(pd.DataFrame(st.session_state.person_database), use_container_width=True)

def roaming_detection_page():
    st.header("🕵️ Roaming & DeepFace Detection")
    if not HAS_DEEPFACE:
        st.warning("⚠️ `deepface` library failed to load or requires `tf-keras` package. Basic YOLO features will still run.")
    
    tab1, tab2, tab3 = st.tabs(["Live Monitoring", "Analytics", "DVR Setup"])
    
    with tab1:
        st.subheader("Live Multi-Camera View")
        c1, c2, c3 = st.columns(3)
        with c1:
            dvr = st.selectbox("Select DVR", list(DVR_CONFIGS.keys()))
            conf = st.slider("YOLO Confidence", 0.2, 0.9, 0.5, key="roam_conf")
        with c2:
            views = CAMERA_VIEWS.get(dvr, [])
            # Default to Channel 3 assuming they want channel 301
            chans = st.multiselect("Channels", list(range(1, TOTAL_CHANNELS+1)), default=[3])
        with c3:
            st.write("") # Spacing
            if st.button("▶ Start Roaming Stream", use_container_width=True):
                st.session_state.roam_run_stream = True
                for ch in chans[:MAX_CAMERAS]:
                    loc = views[ch-1] if ch-1 < len(views) else f"Camera {ch}"
                    t = threading.Thread(target=process_camera, args=(dvr, ch, conf, loc, st.session_state.embeddings, st.session_state.dvr_logins[dvr]), daemon=True)
                    add_script_run_ctx(t)
                    t.start()
            if st.button("⏹ Stop Roaming Stream", use_container_width=True):
                st.session_state.roam_run_stream = False
        
        if st.session_state.roam_run_stream:
            col_live, col_unk = st.columns([3, 1])
            with col_live:
                st.markdown("#### 📹 Live Feeds")
                live_placeholder = st.empty()
            with col_unk:
                st.markdown("#### 📸 Unknown Captures")
                unknown_placeholder = st.empty()
                
            while st.session_state.roam_run_stream:
                with shared_data.lock:
                    frames = shared_data.frames.copy()
                    unknowns = shared_data.unknown_captures.copy()
                    
                with live_placeholder.container():
                    if frames:
                        cols = st.columns(max(1, len(frames)))
                        for i, (ch, f) in enumerate(frames.items()):
                            cols[i].image(f, channels="BGR", use_container_width=True)
                    else:
                        st.info("🔄 Waiting for camera feeds...")
                        
                with unknown_placeholder.container():
                    if unknowns:
                        # Display the 4 most recent unknown faces from top to bottom
                        for unk in reversed(unknowns[-4:]):  
                            if os.path.exists(unk["image_path"]):
                                st.image(unk["image_path"], caption=f"📍 {unk['location']} | 🕒 {unk['timestamp'].strftime('%I:%M:%S %p')}", use_container_width=True)
                    else:
                        st.info("👤 No unknown persons detected recently.")
                        
                time.sleep(1)

    with tab2:
        st.subheader("Analytics")
        st.dataframe(pd.DataFrame(st.session_state.attendance_data))

    with tab3:
        st.subheader("DVR Setup Configuration")
        st.json(st.session_state.dvr_logins)

def bus_management():
    st.header("🚌 Bus Management (ANPR)")
    st.info("Automatic Number Plate Recognition (ANPR) tracking buses moving IN and OUT of the campus.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Main Gate Stream")
        # Placeholder for gate camera
        st.image("https://images.unsplash.com/photo-1544620347-c4fd4a3d5957?auto=format&fit=crop&q=80&w=800")
        
        if st.button("📸 Simulate Plate Detection", use_container_width=True):
            plate = f"TN-45-AB-{np.random.randint(1000, 9999)}"
            bus_no = f"BUS-{np.random.randint(1, 20)}"
            status = np.random.choice(["IN", "OUT"])
            
            now = datetime.now()
            st.session_state.bus_logs.insert(0, {
                "Date": now.strftime("%Y-%m-%d"),
                "Time": now.strftime("%I:%M:%S %p"),
                "Bus No": bus_no, 
                "Plate Number": plate, 
                "Status": status
            })
            st.success(f"Captured: {bus_no} ({plate}) - {status}")

    with col2:
        st.subheader("📋 Live Bus Logs")
        if st.session_state.bus_logs:
            st.dataframe(pd.DataFrame(st.session_state.bus_logs), use_container_width=True, hide_index=True)
        else:
            st.info("No bus movements detected yet.")

# =====================================================
# MAIN APP ROUTING & SIDEBAR
# =====================================================
def main():
    st.set_page_config(page_title="Smart Campus AI", layout="wide", page_icon="🎓")
    apply_custom_css()
    
    # Initialize DBs on first run
    if not st.session_state.embeddings: st.session_state.embeddings = load_embeddings()
    if not st.session_state.person_database: st.session_state.person_database = load_person_database()
    
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=70)
        st.title("Smart Campus AI")
        st.markdown("---")
        
        if HAS_OPTION_MENU:
            page = option_menu(
                menu_title=None,
                options=["Dashboard", "Lab Utilities", "Classroom Attendance", "Roaming Detection", "Bus Management", "Settings & Dataset Training"],
                icons=["speedometer2", "pc-display-horizontal", "people-fill", "person-bounding-box", "bus-front-fill", "gear"],
                default_index=0,
                styles={"nav-link-selected": {"background-color": "rgba(0, 255, 157, 0.15)", "border-left": "4px solid #00ff9d"}}
            )
        else:
            page = st.radio("Navigation", ["Dashboard", "Lab Utilities", "Classroom Attendance", "Roaming Detection", "Bus Management", "Settings & Dataset Training"])
            
        st.divider()
        st.subheader("🔗 External Portals")
        st.link_button("🖐️ Biometric Attendance", "http://192.168.1.6", use_container_width=True)
        st.link_button("⚡ Power & Voltage Control", "http://intel.dreamyoursinfotech.com", use_container_width=True)
        
        st.divider()
        st.caption("🟢 **System Active**")

    # Routing logic (stop standard streams on page change)
    if 'last_page' not in st.session_state: st.session_state.last_page = page
    if st.session_state.last_page != page:
        st.session_state.run_stream = False
        st.session_state.last_page = page

    if page == "Dashboard": show_dashboard()
    elif page == "Lab Utilities": lab_management()
    elif page == "Classroom Attendance": classroom_attendance()
    elif page == "Roaming Detection": roaming_detection_page()
    elif page == "Bus Management": bus_management()
    elif page == "Settings & Dataset Training": dataset_training_page()

if __name__ == "__main__":
    main()