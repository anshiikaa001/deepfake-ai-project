import gradio as gr
from model import predict_image
from utils import read_image

def detect(file):
    image = read_image(file)
    label, confidence = predict_image(image)
    return f"Prediction: {label} | Confidence: {confidence:.2f}"

interface = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="filepath"),
    outputs="text",
    title="DeepFake Detection AI"
)

interface.launch(share=True)

