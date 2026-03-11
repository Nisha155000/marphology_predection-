import cv2
import numpy as np

def compute_exg(img_rgb):
    f = img_rgb.astype(np.float32)
    total = f.sum(axis=2) + 1e-6
    r, g, b = f[:,:,0]/total, f[:,:,1]/total, f[:,:,2]/total
    return (2*g - r - b).astype(np.float32)

def segment(img_rgb, exg_thresh=0.02):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(hsv, np.array([20,30,30]), np.array([100,255,255]))
    exg = compute_exg(img_rgb)
    exg_mask = (exg > exg_thresh).astype(np.uint8) * 255
    combined = cv2.bitwise_or(hsv_mask, exg_mask)
    return hsv_mask, exg_mask, combined, exg

def connected_components(mask, min_area=200):
    bm = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bm)
    clean = np.zeros_like(labels)
    new_id = 1
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = new_id
            new_id += 1
    return clean.astype(np.int32), new_id - 1
