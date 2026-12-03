
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter

st.set_page_config(
    page_title="PCB Component Detection",
    page_icon="🔌",
    layout="wide"
)

st.title("🔌 PCB Component Detection")
st.write(
    "AI-Based PCB Component Identification "
    "Using Statistical Pattern Recognition"
)

@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
    st.success("AI Model Loaded Successfully!")

    uploaded_file = st.file_uploader(
        "Upload PCB Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded PCB Image")
        st.image(image, use_container_width=True)

        if st.button("Detect Components"):
            with st.spinner("Detecting PCB Components..."):
                results = model.predict(
                    image,
                    conf=0.25
                )

                result = results[0]
                annotated_image = result.plot()[:, :, ::-1]

                st.subheader("Detection Results")
                st.image(
                    annotated_image,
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
    st.error(f"Model loading error: {e}")
