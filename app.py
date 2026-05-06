import streamlit as st
import cv2
import pandas as pd
import numpy as np
import time
import os
import threading

# --- CRITICAL FIX: Set Env variables before importing AI libraries ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Fix for TensorFlow 2.16+ ValueError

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
except Exception as e: 
    print(f"DeepFace disabled due to error: {e}")
    HAS_DEEPFACE = False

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
}

DVR_CONFIGS = {
    "Main Entrance DVR": {"ip": "131.131.50.4", "username": "admin", "password": "Itdept2021@", "port": "554"},
}

# The Master Camera List - mapped exactly to the IP addresses you provided
CAM_LIST = [
    {"key": "lab_101", "url": RTSP_URL_TEMPLATE.format(**CAM_CONFIG["lab_101"]), "type": "standard", "loc": "Lab 101"},
    {"key": "classroom_102", "url": RTSP_URL_TEMPLATE.format(**CAM_CONFIG["classroom_102"]), "type": "standard", "loc": "Classroom 102"},
    {"key": "classroom_701", "url": RTSP_URL_TEMPLATE.format(**CAM_CONFIG["classroom_701"]), "type": "standard", "loc": "Classroom 701"},
    {"key": "roaming_main", "url": f"rtsp://{DVR_CONFIGS['Main Entrance DVR']['username']}:{DVR_CONFIGS['Main Entrance DVR']['password']}@{DVR_CONFIGS['Main Entrance DVR']['ip']}:{DVR_CONFIGS['Main Entrance DVR']['port']}/Streaming/Channels/301", "type": "roaming", "loc": "Main Gate Corridor"}
]

KNOWN_DIR, UNKNOWN_DIR = "known_faces", "unknown_faces"
LOG_FILE = "attendance_log.csv"
PERSON_DB_FILE = "person_database.csv"
FRAME_W, FRAME_H = 640, 360

os.makedirs(KNOWN_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)
os.makedirs(os.path.join(KNOWN_DIR, "students"), exist_ok=True)
os.makedirs(os.path.join(KNOWN_DIR, "staff"), exist_ok=True)

# =====================================================
# SESSION STATE & GLOBAL SHARED MEMORY
# =====================================================
class GlobalSharedData:
    def __init__(self):
        self.frames = {}
        self.counts = {
            "lab_101": {"total": 0, "students": 0, "staff": 0, "unknown": 0},
            "classroom_102": {"total": 0, "students": 0, "staff": 0, "unknown": 0},
            "classroom_701": {"total": 0, "students": 0, "staff": 0, "unknown": 0},
            "roaming_main": {"total": 0, "students": 0, "staff": 0, "unknown": 0}
        }
        self.camera_status = {}
        self.unknown_captures = []
        self.attendance_data = []
        self.embeddings = []
        self.settings = {
            "conf": 0.25,
            "iou": 0.45,
            "face_rec": False,
            "threshold": 0.60
        }
        self.lock = threading.Lock()

    def update(self, key, frame=None, counts=None, status=None):
        with self.lock:
            if frame is not None: self.frames[key] = frame
            if counts is not None: self.counts[key] = counts
            if status is not None: self.camera_status[key] = status
            
    def add_unknown_capture(self, filename, timestamp, location):
        with self.lock:
            self.unknown_captures.append({
                "filename": filename, "timestamp": timestamp, "location": location,
                "image_path": os.path.join(UNKNOWN_DIR, filename)
            })
            if len(self.unknown_captures) > 20:
                self.unknown_captures = self.unknown_captures[-20:]

# Protect shared memory across Streamlit reruns
@st.cache_resource
def get_shared_data():
    return GlobalSharedData()

shared_data = get_shared_data()

default_state = {
    "bus_logs": [], "lab_102_sim": 12, "person_database": [],
}
for key, val in default_state.items():
    if key not in st.session_state:
        st.session_state[key] = val

# =====================================================
# DATABASE HELPERS
# =====================================================
def load_person_database():
    if os.path.exists(PERSON_DB_FILE):
        try: return pd.read_csv(PERSON_DB_FILE).to_dict('records')
        except: return []
    return []

def save_person_database():
    if st.session_state.person_database:
        try: pd.DataFrame(st.session_state.person_database).to_csv(PERSON_DB_FILE, index=False)
        except Exception as e: st.error(f"Error saving database: {e}")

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
        with shared_data.lock:
            shared_data.embeddings = load_embeddings()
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

def save_unknown(crop, location, last_saves):
    try:
        timestamp = datetime.now()
        filename = f"unknown_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
        if crop is None or crop.size == 0: return None
        curr_t = time.time()
        if location in last_saves and curr_t - last_saves.get(location, 0) < 30: return None
        cv2.imwrite(os.path.join(UNKNOWN_DIR, filename), crop)
        last_saves[location] = curr_t
        shared_data.add_unknown_capture(filename, timestamp, location)
        return filename
    except: return None

def log_attendance(name, cat, loc):
    try:
        shared_data.attendance_data.append({"timestamp": datetime.now(), "name": name, "category": cat, "camera_location": loc})
        pd.DataFrame(shared_data.attendance_data).to_csv(LOG_FILE, index=False)
    except: pass

# =====================================================
# AUTONOMOUS BACKGROUND ENGINE (MULTI-THREADED)
# =====================================================
def process_camera_stream(cam_config, shared_state):
    """Dedicated background thread for a single camera to prevent blocking."""
    key = cam_config["key"]
    url = cam_config["url"]
    cam_type = cam_config["type"]
    loc = cam_config["loc"]

    model = YOLO("yolov8n.pt") if HAS_YOLO else None
    face_cooldowns = {}
    unknown_cooldowns = {}
    frame_counter = 0

    while True:
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            shared_state.update(key, status="⚠️ Connection Failed. Retrying...")
            time.sleep(5)
            continue

        shared_state.update(key, status="✅ Live")

        while True:
            # Pull global UI settings safely
            with shared_state.lock:
                conf = shared_state.settings["conf"]
                iou = shared_state.settings["iou"]
                face_rec = shared_state.settings["face_rec"]
                threshold = shared_state.settings["threshold"]
                embeddings = shared_state.embeddings

            for _ in range(2): cap.grab()
            ret, frame = cap.retrieve()

            if not ret:
                shared_state.update(key, status="⚠️ Stream Lost. Reconnecting...")
                break # Break inner loop to rebuild the VideoCapture connection

            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            s_cnt, t_cnt, u_cnt = 0, 0, 0

            if model:
                results = model(frame, classes=[0], conf=conf, iou=iou, verbose=False)
                persons = [b for r in results for b in r.boxes]

                for b in persons:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    crop = frame[y1:y2, x1:x2]

                    label = "Student" if cam_type == "standard" else "Unknown"
                    color = (0, 255, 157) if cam_type == "standard" else (0, 0, 255)
                    cat = "students" if cam_type == "standard" else "unknown"
                    match = None

                    # DeepFace Face Recognition logic
                    if (face_rec or cam_type == "roaming") and embeddings and HAS_DEEPFACE and crop.shape[0] > 40 and crop.shape[1] > 40:
                        try:
                            emb_result = DeepFace.represent(img_path=crop, model_name="OpenFace", enforce_detection=False, detector_backend="opencv")
                            if emb_result:
                                emb = np.array(emb_result[0]["embedding"])
                                best_sim = -1
                                for e, n, c_cat in embeddings:
                                    sim = cosine_similarity(e, emb)
                                    if sim > best_sim: best_sim, match, cat = sim, n, c_cat

                                if best_sim >= threshold:
                                    label = match
                                    color = (0, 255, 0) if cat == "students" else (0, 165, 255)
                                    
                                    curr_t = time.time()
                                    if match not in face_cooldowns or curr_t - face_cooldowns.get(match, 0) > 300:
                                        log_attendance(match, cat, loc)
                                        face_cooldowns[match] = curr_t
                                else:
                                    if cam_type == "roaming" and frame_counter % 15 == 0:
                                        save_unknown(crop, loc, unknown_cooldowns)
                        except: pass

                    if cat == "students": s_cnt += 1
                    elif cat == "staff": t_cnt += 1
                    else: u_cnt += 1

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            total = s_cnt + t_cnt + u_cnt
            cv2.putText(frame, f"S:{s_cnt} T:{t_cnt} U:{u_cnt}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            
            shared_state.update(key, frame=frame, counts={"students": s_cnt, "staff": t_cnt, "unknown": u_cnt, "total": total}, status="✅ Live")

            frame_counter += 1
            time.sleep(0.01) # Prevent CPU hogging

        cap.release()
        time.sleep(1)

@st.cache_resource
def start_vision_engine():
    """Initializes isolated background threads per camera. Won't restart unnecessarily on UI reload."""
    threads = []
    for c in CAM_LIST:
        t = threading.Thread(target=process_camera_stream, args=(c, shared_data), daemon=True)
        t.start()
        threads.append(t)
    return threads

# =====================================================
# UI HELPERS & CSS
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

# =====================================================
# PAGE COMPONENTS
# =====================================================
def show_dashboard():
    st.header("🏫 Smart Campus Overview")
    dash_container = st.empty()
    
    # Live updating dashboard loop
    while True:
        with dash_container.container():
            with shared_data.lock:
                counts = shared_data.counts.copy()
            
            # Apply Manual UI Offsets to the raw AI numbers
            lab_101_count = max(0, counts.get("lab_101", {}).get("total", 0) + st.session_state.get("offset_lab_101", 0))
            class_102_count = max(0, counts.get("classroom_102", {}).get("total", 0) + st.session_state.get("offset_classroom_102", 0))
            class_701_count = max(0, counts.get("classroom_701", {}).get("total", 0) + st.session_state.get("offset_classroom_701", 0))
            
            roam = counts.get("roaming_main", {})
            roaming_students = roam.get("students", 0) + roam.get("unknown", 0)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Lab 101 Occupancy", lab_101_count, delta="Live Auto")
            c2.metric("Class 102 Attendance", class_102_count, delta="Live Auto")
            c3.metric("Class 701 Attendance", class_701_count, delta="Live Auto")
            c4.metric("Roaming Corridors", roaming_students, delta="Active Tracking")

            st.divider()
            st.subheader("📊 Space Optimization & Venue Allocation")
            alloc_col1, alloc_col2 = st.columns(2)

            lab_capacity = 50
            class_capacity = 60
            lab_102_count = st.session_state.lab_102_sim

            with alloc_col1:
                st.markdown("### 🧪 Lab Status")
                st.progress(min(lab_101_count / lab_capacity, 1.0), text=f"Lab 101: {lab_101_count}/{lab_capacity} Occupied")
                st.progress(min(lab_102_count / lab_capacity, 1.0), text=f"Lab 102 (Sim): {lab_102_count}/{lab_capacity} Occupied")

                if lab_101_count > lab_102_count + 10: st.warning(f"⚠️ **Lab 101** is more occupied. Consider moving **{int((lab_101_count - lab_102_count)/2)} students** to Lab 102.")
                elif lab_102_count > lab_101_count + 10: st.warning(f"⚠️ **Lab 102** is more occupied. Consider moving **{int((lab_102_count - lab_101_count)/2)} students** to Lab 101.")
                else: st.success("✅ Lab distribution is perfectly balanced.")

            with alloc_col2:
                st.markdown("### 📚 Classroom Status")
                st.progress(min(class_102_count / class_capacity, 1.0), text=f"Class 102: {class_102_count}/{class_capacity} Occupied")
                st.progress(min(class_701_count / class_capacity, 1.0), text=f"Class 701: {class_701_count}/{class_capacity} Occupied")

                if class_102_count > class_701_count + 10: st.warning(f"⚠️ **Class 102** is more occupied. Consider shifting **{int((class_102_count - class_701_count)/2)} students** to Class 701.")
                elif class_701_count > class_102_count + 10: st.warning(f"⚠️ **Class 701** is more occupied. Consider shifting **{int((class_701_count - class_102_count)/2)} students** to Class 102.")
                else: st.success("✅ Classroom distribution is perfectly balanced.")

            st.divider()
            st.subheader("🚌 Campus Movement & Transportation")
            col_r1, col_r2, col_r3 = st.columns([1, 1, 2])
            
            with col_r1:
                st.markdown("#### 🚶 Roaming Status")
                st.metric("Total Roaming Detected", roaming_students)
                
            with col_r2:
                st.markdown("#### 🚌 Bus Tracking")
                bus_in = len([b for b in st.session_state.bus_logs if b.get('Status') == 'IN'])
                bus_out = len([b for b in st.session_state.bus_logs if b.get('Status') == 'OUT'])
                total_buses = len(st.session_state.bus_logs)
                st.metric("Buses IN (Inside)", bus_in)
                st.metric("Buses OUT (Departed)", bus_out)
                st.metric("Total Movements", total_buses)
                
            with col_r3:
                st.markdown("#### 🔔 Alerts")
                if roaming_students > 20: st.error("🚨 **High Roaming Activity:** A large number of students are roaming outside classrooms/labs. Check corridor cameras.")
                elif roaming_students > 5: st.warning("⚠️ **Moderate Roaming:** Some students are moving through the halls.")
                else: st.success("✅ **Corridors Clear:** Very few or no students are roaming currently.")
                if total_buses > 0: st.info(f"🚍 {total_buses} total bus movements recorded today.")
                else: st.info("🚍 No bus movements recorded yet.")

        time.sleep(1) # Refresh Dashboard every second

def lab_management():
    st.header("🧪 Lab Utility Management")
    st.success("🟢 Autonomous Camera Tracking Active")
    
    col_vid, col_stats = st.columns([2, 1])
    
    with col_stats:
        with st.expander("⚙️ Manage Count"):
            st.number_input("Manual Offset (+/-)", -50, 50, 0, key="offset_lab_101")
        metric_box = st.empty()
        
    with col_vid:
        st.subheader("CCTV: Lab 101")
        vid_box = st.empty()

    # Live UI update loop
    while True:
        with shared_data.lock:
            frame = shared_data.frames.get("lab_101")
            raw_count = shared_data.counts.get("lab_101", {}).get("total", 0)
            status = shared_data.camera_status.get("lab_101", "🔄 Initializing...")
            
        final_count = max(0, raw_count + st.session_state.get("offset_lab_101", 0))
        
        if frame is not None:
            vid_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        else:
            vid_box.info(f"Lab 101 Status: {status}")
            
        metric_box.metric("Confirmed Occupancy", final_count, delta=f"AI Core: {raw_count}")
        time.sleep(0.1)

def classroom_attendance():
    st.header("📚 Classroom Attendance")
    st.success("🟢 Autonomous Camera Tracking Active")
    
    sel = st.selectbox("🎥 Select Camera Feed", ["Classroom 102", "Classroom 701"])
    cam_key = "classroom_102" if sel == "Classroom 102" else "classroom_701"
    
    col_vid, col_stats = st.columns([2, 1])
    with col_stats:
        with st.expander("⚙️ Manage Count"):
            st.number_input("Manual Offset (+/-)", -50, 50, 0, key=f"offset_{cam_key}")
        metric_box = st.empty()
        
    with col_vid:
        st.subheader(f"CCTV: {sel}")
        vid_box = st.empty()

    # Live UI update loop
    while True:
        with shared_data.lock:
            frame = shared_data.frames.get(cam_key)
            raw_count = shared_data.counts.get(cam_key, {}).get("total", 0)
            status = shared_data.camera_status.get(cam_key, "🔄 Initializing...")
            
        final_count = max(0, raw_count + st.session_state.get(f"offset_{cam_key}", 0))
        
        if frame is not None:
            vid_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        else:
            vid_box.info(f"{sel} Status: {status}")
            
        metric_box.metric("Confirmed Attendance", final_count, delta=f"AI Core: {raw_count}")
        time.sleep(0.1)

def dataset_training_page():
    st.header("⚙️ Settings & Face Dataset Training")
    st.info("Train the AI model with student and staff faces so they can be recognized in Lab, Class, and Roaming cameras.")
    
    tab1, tab2, tab3 = st.tabs(["➕ Add New Person", "📋 Database Overview", "🎛️ Global AI Settings"])
    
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
                with shared_data.lock: shared_data.embeddings = load_embeddings()
        with col2:
            st.write(f"**Total Trained Faces:** {len(st.session_state.person_database)}")
        st.dataframe(pd.DataFrame(st.session_state.person_database), use_container_width=True)

    with tab3:
        st.subheader("Global Vision AI Tuning")
        st.caption("Adjusting these applies immediately to all background camera tracking.")
        
        conf = st.slider("Detection Confidence (YOLO)", 0.05, 0.80, shared_data.settings["conf"], 0.05)
        iou = st.slider("Box Overlap Allowance (IoU)", 0.10, 0.95, shared_data.settings["iou"], 0.05)
        face_rec = st.toggle("Enable DeepFace Recognition (Heavy CPU)", shared_data.settings["face_rec"])
        
        if st.button("💾 Apply Global Settings"):
            with shared_data.lock:
                shared_data.settings["conf"] = conf
                shared_data.settings["iou"] = iou
                shared_data.settings["face_rec"] = face_rec
            st.success("Background Vision Engine updated instantly.")

def roaming_detection_page():
    st.header("🕵️ Roaming & DeepFace Detection")
    st.success("🟢 Autonomous Camera Tracking Active - Monitoring Main Gate Hallways")
    
    if not HAS_DEEPFACE:
        st.warning("⚠️ `deepface` library failed to load or requires `tf-keras` package. Generic tracking will run instead.")
    
    col_live, col_unk = st.columns([3, 1])
    with col_live:
        st.markdown("#### 📹 Live Corridor Feeds")
        live_placeholder = st.empty()
    with col_unk:
        st.markdown("#### 📸 Unknown Captures")
        unknown_placeholder = st.empty()
            
    while True:
        with shared_data.lock:
            frame = shared_data.frames.get("roaming_main")
            status = shared_data.camera_status.get("roaming_main", "🔄 Initializing...")
            unknowns = shared_data.unknown_captures.copy()
            
        with live_placeholder.container():
            if frame is not None:
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            else:
                st.info(f"Roaming Camera Status: {status}")
                
        with unknown_placeholder.container():
            if unknowns:
                for unk in reversed(unknowns[-3:]):  # Show top 3
                    if os.path.exists(unk["image_path"]):
                        st.image(unk["image_path"], caption=f"📍 {unk['location']} | 🕒 {unk['timestamp'].strftime('%I:%M:%S %p')}", use_container_width=True)
            else:
                st.info("👤 No unknown persons detected.")
                
        time.sleep(0.1)

def bus_management():
    st.header("🚌 Bus Management (ANPR)")
    st.info("Automatic Number Plate Recognition (ANPR) tracking buses moving IN and OUT of the campus.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Main Gate Stream")
        st.image("https://images.unsplash.com/photo-1544620347-c4fd4a3d5957?auto=format&fit=crop&q=80&w=800")
        
        if st.button("📸 Simulate Plate Detection", use_container_width=True):
            plate = f"TN-45-AB-{np.random.randint(1000, 9999)}"
            bus_no = f"BUS-{np.random.randint(1, 20)}"
            status = np.random.choice(["IN", "OUT"])
            now = datetime.now()
            st.session_state.bus_logs.insert(0, {
                "Date": now.strftime("%Y-%m-%d"),
                "Time": now.strftime("%I:%M:%S %p"),
                "Bus No": bus_no, "Plate Number": plate, "Status": status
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
    
    # 🚀 LAUNCH AUTONOMOUS ENGINE ONCE 🚀
    if not st.session_state.person_database: 
        st.session_state.person_database = load_person_database()
        with shared_data.lock: shared_data.embeddings = load_embeddings()
        
    start_vision_engine()
    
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
        st.caption("🟢 **Autonomous Engine Active**")

    # Routing logic
    if page == "Dashboard": show_dashboard()
    elif page == "Lab Utilities": lab_management()
    elif page == "Classroom Attendance": classroom_attendance()
    elif page == "Roaming Detection": roaming_detection_page()
    elif page == "Bus Management": bus_management()
    elif page == "Settings & Dataset Training": dataset_training_page()

if __name__ == "__main__":
    main()