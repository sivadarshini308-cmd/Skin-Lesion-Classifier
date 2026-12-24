from tensorflow.keras.applications.resnet50 import preprocess_input

def resnet_normalize(image_rgb):
    """Takes an RGB image with values 0-255 and returns ResNet50 input."""
    # astype makes a float copy, so the original image is not changed
    image = image_rgb.astype("float32")
    return preprocess_input(image)