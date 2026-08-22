import streamlit as st
import cv2
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="Traffic Monitoring System",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Traffic Monitoring System")
st.write("AI-powered vehicle detection and traffic density analysis using YOLOv8.")

# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO("yolov8m.pt")

model = load_model()

# Upload image
uploaded_file = st.file_uploader(
    "Upload a traffic image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read uploaded image
    file_bytes = uploaded_file.read()
    image = cv2.imdecode(
        __import__("numpy").frombuffer(file_bytes, dtype=__import__("numpy").uint8),
        cv2.IMREAD_COLOR
    )

    # Display original image
    st.subheader("📷 Uploaded Image")
    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        use_container_width=True
    )

    # Detect vehicles
    results = model(
        image,
        classes=[1, 2, 3, 5, 7]
    )

    # Counters
    bicycle_count = 0
    car_count = 0
    motorcycle_count = 0
    bus_count = 0
    truck_count = 0

    # Count vehicles
    for box in results[0].boxes:

        class_id = int(box.cls[0])

        if class_id == 1:
            bicycle_count += 1

        elif class_id == 2:
            car_count += 1

        elif class_id == 3:
            motorcycle_count += 1

        elif class_id == 5:
            bus_count += 1

        elif class_id == 7:
            truck_count += 1

    # Total vehicles
    total = (
        bicycle_count
        + car_count
        + motorcycle_count
        + bus_count
        + truck_count
    )

    # Traffic density
    if total <= 10:
        traffic_density = "Low"
    elif total <= 25:
        traffic_density = "Medium"
    else:
        traffic_density = "High"

    # Display results
    st.subheader("📊 Traffic Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🚗 Cars", car_count)

    with col2:
        st.metric("🏍️ Motorcycles", motorcycle_count)

    with col3:
        st.metric("🚌 Buses", bus_count)

    col4, col5, col6 = st.columns(3)

    with col4:
        st.metric("🚲 Bicycles", bicycle_count)

    with col5:
        st.metric("🚛 Trucks", truck_count)

    with col6:
        st.metric("🚦 Total Vehicles", total)

    st.info(f"Traffic Density: **{traffic_density}**")

    # Draw bounding boxes
    result_image = results[0].plot()

    # Display detection result
    st.subheader("🔍 Detection Result")

    st.image(
        cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB),
        use_container_width=True
    )