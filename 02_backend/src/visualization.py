import cv2
import numpy as np

# -------visualization.py--------
def draw_debug(bgr, groups, rejected=None):
    out=bgr.copy()
    ov=cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32)
    PAL=[(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255),(255,255,0),
         (0,128,255),(255,128,0),(128,0,255),(0,255,128),(255,0,128),(128,255,0)]
    for gi,g in enumerate(groups):
        bgr_col=PAL[gi%len(PAL)]
        rgb_col=np.array([bgr_col[2],bgr_col[1],bgr_col[0]],np.float32)
        for o in g["items"]:
            ov[o["mask"]]=0.40*ov[o["mask"]]+0.60*rgb_col
            x1,y1,x2,y2=o["bbox"]
            cv2.rectangle(out,(x1,y1),(x2,y2),bgr_col,2)
        if g["qr"] is not None:
            cx,cy=map(int,g["qr"]["center"])
            if g["qr"].get("poly") is not None:
                cv2.polylines(out,[g["qr"]["poly"].astype(int)],True,(0,255,0),2)
            cv2.circle(out,(cx,cy),6,(0,255,0),-1)
            cv2.putText(out,f"G{gi}:{len(g['items'])}",(cx+8,cy-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    if rejected:
        for o in rejected:
            x1,y1,x2,y2=o["bbox"]
            cv2.rectangle(out,(x1,y1),(x2,y2),(160,160,160),2)
    ov_bgr=cv2.cvtColor(ov.astype(np.uint8), cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(out,0.6,ov_bgr,0.4,0)
