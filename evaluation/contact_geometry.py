"""Image-space base support proxies. They do not measure distance or ground contact."""
import cv2
import numpy as np

def mask_base_contact(object_mask,paving_mask):
    """Use object pixels near the lowest substantial rows, then inspect just below them."""
    ys,xs=np.nonzero(object_mask)
    if not len(ys):return None
    base_y=int(np.quantile(ys,.99));top_y=int(ys.min());height=max(1,base_y-top_y)
    band=max(2,round(height*.025));foot_x=np.unique(xs[(ys>=base_y-band)&(ys<=base_y)])
    if not len(foot_x):return None
    h,w=paving_mask.shape;lo=max(0,base_y);hi=min(h,base_y+max(3,round(height*.025))+1)
    # A clipped base cannot provide evidence about support beneath it.
    if hi-lo<2 or base_y>=h-2:return None
    radius=max(3,round(min(h,w)*.004))|1
    paving=cv2.dilate((paving_mask>0).astype(np.uint8),np.ones((radius,radius),np.uint8))
    region=paving[lo:hi,foot_x]
    return float(region.mean()) if region.size else None

def mask_base_boundary_geometry(object_mask,paving_mask):
    """Same base projection, with separate inside/core/near evidence for boundary uncertainty."""
    ys,xs=np.nonzero(object_mask)
    if not len(ys):return None
    base_y=int(np.quantile(ys,.99));height=max(1,base_y-int(ys.min()));band=max(2,round(height*.025))
    foot_x=np.unique(xs[(ys>=base_y-band)&(ys<=base_y)]);h,w=paving_mask.shape
    lo=max(0,base_y);hi=min(h,base_y+max(3,round(height*.025))+1)
    if not len(foot_x) or hi-lo<2 or base_y>=h-2:return None
    binary=(paving_mask>0).astype(np.uint8);distance=cv2.distanceTransform(binary,cv2.DIST_L2,5);margin=max(2,round(min(h,w)*.004))
    core=float((distance[lo:hi,foot_x]>=margin).mean());inside=float(binary[lo:hi,foot_x].mean());near=mask_base_contact(object_mask,paving_mask)
    return dict(core_fraction=core,inside_fraction=inside,near_fraction=near,boundary_margin_pixels=margin,base_y=base_y,foot_x=foot_x.tolist(),support_y_range=[lo,hi])
