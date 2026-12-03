
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter

st.set_page_config(
    page_title="AI-Based PCB Detection System",
    page_icon="🔌",
    layout="wide"
)

st.title("🔌 AI-Based PCB Detection System")

st.write(
    "PCB Component Identification and "
    "Surface Defect Detection Using AI"
)

# Load Component Detection Model
@st.cache_resource
def load_component_model():
    return YOLO("best.pt")

# Load PCB Defect Detection Model
@st.cache_resource
def load_defect_model():
    return YOLO("best_defect.pt")


# Two separate detection sections
tab1, tab2 = st.tabs([
    "🔌 Component Detection",
    "⚠️ PCB Surface Defect Detection"
])


# COMPONENT DETECTION
with tab1:

    st.header("PCB Component Detection")

    st.write(
        "Identify electronic components present on a PCB."
    )

    uploaded_component = st.file_uploader(
        "Upload PCB Image",
        type=["jpg", "jpeg", "png"],
        key="component_upload"
    )

    if uploaded_component is not None:

        image = Image.open(
            uploaded_component
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded PCB Image",
            use_container_width=True
        )

        if st.button("Detect Components"):

            try:
                with st.spinner(
                    "Detecting PCB Components..."
                ):

                    model = load_component_model()

                    results = model.predict(
                        image,
                        conf=0.25
                    )

                    result = results[0]

                    annotated = result.plot()[:, :, ::-1]

                st.subheader("Detection Results")

                st.image(
                    annotated,
                    caption="Detected PCB Components",
                    use_container_width=True
                )

                names = result.names

                detected = [
                    names[int(box.cls[0])]
                    for box in result.boxes
                ]

                counts = Counter(detected)

                st.subheader("Component Summary")

                if counts:

                    for component, quantity in counts.items():
                        st.write(
                            f"**{component}:** {quantity}"
                        )

                    st.success(
                        f"Total components detected: {len(detected)}"
                    )

                else:
                    st.warning("No components detected.")

            except Exception as e:
                st.error(f"Detection error: {e}")


# PCB SURFACE DEFECT DETECTION
with tab2:

    st.header("PCB Surface Defect Detection")

    st.write(
        "Identify visible PCB surface manufacturing defects."
    )

    uploaded_defect = st.file_uploader(
        "Upload PCB Image for Defect Detection",
        type=["jpg", "jpeg", "png"],
        key="defect_upload"
    )

    if uploaded_defect is not None:

        defect_image = Image.open(
            uploaded_defect
        ).convert("RGB")

        st.image(
            defect_image,
            caption="Uploaded PCB Image",
            use_container_width=True
        )

        if st.button("Detect PCB Defects"):

            try:
                with st.spinner(
                    "Detecting PCB Surface Defects..."
                ):

                    defect_model = load_defect_model()

                    results = defect_model.predict(
                        defect_image,
                        conf=0.25
                    )

                    result = results[0]

                    annotated = result.plot()[:, :, ::-1]

                st.subheader("Defect Detection Results")

                st.image(
                    annotated,
                    caption="Detected PCB Surface Defects",
                    use_container_width=True
                )

                names = result.names

                detected = [
                    names[int(box.cls[0])]
                    for box in result.boxes
                ]

                counts = Counter(detected)

                st.subheader("Defect Summary")

                if counts:

                    for defect, quantity in counts.items():
                        st.write(
                            f"**{defect}:** {quantity}"
                        )

                    st.success(
                        f"Total defects detected: {len(detected)}"
                    )

                else:
                    st.info(
                        "No surface defects detected by the model."
                    )

                st.warning(
                    "These are AI model predictions of visible "
                    "surface defects, not confirmation of electrical "
                    "functionality or electrical faults. "
                    "Results should be reviewed."
                )

            except Exception as e:
                st.error(f"Detection error: {e}")


st.divider()

st.caption(
    "MPhil Project | Statistical Pattern Recognition | "
    "YOLOv8-based PCB Detection"
)
