import numpy as np
import pandas as pd
import cv2

HEALTHY=1; STRESSED=2; DRY=3
COLOURS = {HEALTHY:(34,197,94), STRESSED:(234,179,8), DRY:(239,68,68), 0:(30,41,59)}
NAMES   = {HEALTHY:"Healthy", STRESSED:"Moderately Stressed", DRY:"Dry/Degraded"}

def classify(df):
    labels = pd.Series(STRESSED, index=df.index, dtype=int)
    h = (df["mean_exg"] >= 0.08) & (df["dry_pct"] < 20)
    d = (df["mean_exg"] < 0.02)  | (df["dry_pct"] >= 55)
    labels[h] = HEALTHY
    labels[d] = DRY
    labels[h & d] = DRY
    return labels

def build_health_map(label_map, df):
    h,w = label_map.shape
    hmap = np.zeros((h,w,3), dtype=np.uint8)
    hmap[:] = COLOURS[0]
    if df.empty or "health_class" not in df.columns:
        return hmap
    for _,row in df.iterrows():
        c = COLOURS.get(int(row["health_class"]), (128,128,128))
        hmap[label_map == int(row["label_id"])] = c
    return hmap

def overlay(img_rgb, hmap, alpha=0.55):
    if hmap.shape[:2] != img_rgb.shape[:2]:
        hmap = cv2.resize(hmap, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(hmap.astype(np.uint8), alpha, img_rgb.astype(np.uint8), 1-alpha, 0)
