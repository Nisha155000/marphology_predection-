import cv2
import numpy as np

def get_se(size=5, shape="ellipse"):
    s = size if size % 2 == 1 else size + 1
    shapes = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(shapes.get(shape, cv2.MORPH_ELLIPSE), (s, s))

def refine(mask, open_size=5, close_size=9):
    se_o = get_se(open_size)
    se_c = get_se(close_size)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se_o)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, se_c)
    eroded = cv2.erode(mask, get_se(5))
    dilated = cv2.dilate(mask, get_se(5))
    return opened, closed, eroded, dilated
