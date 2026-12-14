"""Fit PCA to synthetic 24x24 images and sample new images in latent space."""
import argparse
from pathlib import Path
import numpy as np

SIDE=24

def fit(seed=42):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:SIDE,:SIDE]
    cx,cy=rng.uniform(6,18,(2,96,1,1))
    width=rng.uniform(2,5,(96,1,1))
    images=np.exp(-((x-cx)**2+(y-cy)**2)/(2*width**2)).reshape(96,-1)
    mean=images.mean(axis=0)
    _,s,basis=np.linalg.svd(images-mean,full_matrices=False)
    return mean,s[:8]/np.sqrt(len(images)-1),basis[:8]

def sample(model,seed=42):
    mean,scale,basis=model
    z=np.random.default_rng(seed).normal(size=(4,len(scale)))*scale
    return np.clip(mean+z@basis,0,1).reshape(4,SIDE,SIDE)

def pgm(path,images):
    grid=np.concatenate(images,axis=1)
    path.write_bytes(f"P5\n{grid.shape[1]} {grid.shape[0]}\n255\n".encode()+
                     np.rint(grid*255).astype(np.uint8).tobytes())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,default=Path("latent.pgm"))
    a=p.parse_args()
    pgm(a.output,sample(fit(),a.seed))
