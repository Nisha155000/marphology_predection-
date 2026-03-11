import cv2
import numpy as np

def preprocess(img_rgb, target_size=(512, 512)):
    resized = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (5, 5), 1.0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    channels = cv2.split(blurred)
    enhanced = cv2.merge([clahe.apply(c) for c in channels])
    gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
    return resized, blurred, enhanced, gray
