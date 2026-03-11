import numpy as np
import cv2
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

def extract_all(label_map, img_rgb, exg, min_area=200):
    records = []
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    green = img_rgb[:,:,1]

    for lbl in range(1, label_map.max()+1):
        px = label_map == lbl
        if px.sum() < min_area:
            continue
        exg_px = exg[px]
        area = int(px.sum())
        mean_exg = float(exg_px.mean())
        dry_pct = float((exg_px < 0.0).sum() / area * 100)
        mean_hue = float(hsv[:,:,0][px].mean())
        mean_sat = float(hsv[:,:,1][px].mean())
        mean_val = float(hsv[:,:,2][px].mean())

        rows, cols = np.where(px)
        r0,r1,c0,c1 = rows.min(),rows.max()+1,cols.min(),cols.max()+1
        crop = green[r0:r1,c0:c1].copy()
        crop[~px[r0:r1,c0:c1]] = 0
        q = np.floor(crop.astype(float)/256*64).astype(np.uint8)
        q = np.clip(q, 0, 63)
        glcm = graycomatrix(q,[1],[0,np.pi/4,np.pi/2,3*np.pi/4],levels=64,symmetric=True,normed=True)
        contrast = float(graycoprops(glcm,'contrast').mean())
        energy   = float(graycoprops(glcm,'energy').mean())
        homog    = float(graycoprops(glcm,'homogeneity').mean())

        records.append(dict(label_id=lbl, area=area, mean_exg=mean_exg, dry_pct=dry_pct,
                            mean_hue=mean_hue, mean_sat=mean_sat, mean_val=mean_val,
                            contrast=contrast, energy=energy, homogeneity=homog))
    return pd.DataFrame(records)
