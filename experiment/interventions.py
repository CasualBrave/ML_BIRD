"""Construct paired bird-background images from the frozen pixel arrays."""
import cv2
import numpy as np

from settings import read_json


class Interventions:
    def __init__(self,root):
        self.rows=read_json(root/"manifest.json")
        self.images=np.load(root/"images.npy",mmap_mode="r")
        self.masks=np.load(root/"masks.npy",mmap_mode="r")
        self.real=np.load(root/"real_bank.npy",mmap_mode="r")
        self.ai=np.load(root/"ai_bank.npy")
        self.indices={s:np.array([r["index"] for r in self.rows if r["split"]==s],dtype=int)
                      for s in ("train","probe","validation","test")}
        self.pairs={v:np.array([r[v] for r in self.rows],dtype=int) for v in ("same","cross","shared","ai_tile")}

    def batch(self,view,idx,image=None,mask=None):
        if view=="background_only":
            return self.real[self.pairs["same"][idx]]
        if image is None:
            image=self.images[idx]
        if view=="original":
            return image
        if mask is None:
            mask=np.unpackbits(self.masks[idx],axis=2).astype(bool)[...,None]
        if view.startswith("ai_"):
            category=("ai_water","ai_woodland","ai_open").index(view)
            background=self.ai[category*3 + self.pairs["ai_tile"][idx]]
        elif view=="gray":
            background=np.uint8(128)
        else:
            key=view.split("_")[-1]
            background=self.real[self.pairs[key][idx]]
        if view.startswith("blur_fg"):
            # Normalized masked blur prevents pixels from the original scene from bleeding into the bird.
            blurred=[]
            for im,m in zip(image,mask):
                m=m.astype(np.float32)
                numerator=cv2.GaussianBlur(im*m,(0,0),4)
                denominator=cv2.GaussianBlur(m[:,:,0],(0,0),4)[:,:,None]
                blurred.append(np.clip(numerator/np.maximum(denominator,1e-6),0,255).astype(np.uint8))
            image=np.stack(blurred)
        if view.startswith("blur_bg"):
            background=np.stack([cv2.GaussianBlur(b,(0,0),4) for b in background])
        return np.where(mask,image,background)
