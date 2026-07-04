import cv2
from ultralytics import YOLO
import streamlit as st
import numpy as np
import tempfile
import time

st.title('YOLO8 + Streamlit + OpenCV')

st.sidebar.header('Menu')

model_type = st.sidebar.selectbox('Select model', ['yolov8n.pt', 'yolov9c.pt', 'yolov3u.pt', 'yolov5n.pt'])
conf_value = st.sidebar.slider('Confidence',  1, 100, 50, 1)
input_type = st.sidebar.radio('Input type', ['Image', 'Video', 'Camera'])
start_btn = st.sidebar.button('Start')


model = YOLO(model_type)
all_classes = list(model.names.values())
selected_labels = st.sidebar.multiselect('Select classes for detection', all_classes,
                       default=['person'])
st.sidebar.info(f'Selected {len(selected_labels)} labels')

def detect_objects(frame):
    result = model(frame, stream=True, conf=conf_value/100, verbose=False)
    counts = {}

    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = round(float(n.conf))
            counts[label] = counts.get(label, 0) + 1

            if label not in selected_labels:
                continue
            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}, {conf*100}%', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (110, 115, 0), 2)

    return frame, counts


if input_type == 'Image':
    image_file = st.file_uploader('Upload an image 📸', type=['jpg', 'png', 'jpeg'])
    if image_file and start_btn:
        image_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        frame_label, counts = detect_objects(frame)
        frame_rgb = cv2.cvtColor(frame_label, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, caption="YOLO model's result", use_container_width=True)
        st.write(f'Detected {sum(counts.values())} labels')
        st.json(counts)

elif input_type == 'Video':
    video_file = st.file_uploader('Upload video file', type=['mp4', 'mov', 'avi', 'mkv'])
    if video_file and start_btn:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(video_file.read())
        cap = cv2.VideoCapture(temp_file.name)

        check_video = st.empty()

        total_counts = {}
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_label, counts = detect_objects(frame)
            frame_rgb = cv2.cvtColor(frame_label, cv2.COLOR_BGR2RGB)
            check_video.image(frame_rgb, caption="YOLO model's result")
            total_counts.update(counts)

        cap.release()
        st.write(f'Detected {sum(total_counts.values())} labels')
        st.json(total_counts)

elif input_type == 'Camera' and start_btn:
    cap = cv2.VideoCapture(0)
    start_fps = 0

    stop_btn = st.button('Stop video')
    if stop_btn:
        cap.release()
        cv2.destroyAllWindows()


    check_video = st.empty()
    info_video = st.empty()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning('Camera is not working')
            break
        frame_label, counts = detect_objects(frame)

        end_fps = time.time()
        fps = 1/(end_fps - start_fps) if start_fps != 0 else 0
        start_fps = end_fps

        frame_rgb = cv2.cvtColor(frame_label, cv2.COLOR_BGR2RGB)
        check_video.image(frame_rgb, caption="YOLO model's result")
        info_video.markdown(f'FPS: {fps:.1f}, objects: {sum(counts.values())}')



else:
    st.info('Select classes, model type and click "Start"')


#
# elif input_type == 'Camera' and start_btn:
#     cap = cv2.VideoCapture(0)
#     start_fps = 0
#     check_video = st.empty()
#     info_video = st.empty()
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             st.warning('Camera is closed')
#             break
#
#
#         frame, counts = detect_frame(frame)
#         end_fps = time.time()
#         fps = 1/(end_fps - start_fps) if start_fps != 0 else 0
#         start_fps = end_fps
#
#         cv2.putText(frame, f'fps: {fps:.1f}', (10, 10), cv2.FONT_HERSHEY_SIMPLEX,1,(255, 0, 0), 2)
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         check_video.image(frame_rgb, caption="YOLO model's result", use_container_width=True)
#
#         info_video.markdown(f'FPS: {fps:.1f}, objects: {len(counts)}')
#
#     stop_btn = st.button('Stop')
#     if stop_btn:
#         cap.release()
#
#
# else:
#     st.info('Select classes, model type and click "Start"')


