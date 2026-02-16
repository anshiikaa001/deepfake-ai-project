from PIL import Image

def read_image(file):
    return Image.open(file).convert("RGB")
