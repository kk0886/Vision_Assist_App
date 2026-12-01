"""Portable static inference and image-space occupancy diagnostic."""
from pathlib import Path
import argparse,json,time
from PIL import Image,ImageOps,ImageDraw
import numpy as np
from onnx_obstacles import SegmentONNX
from obstacle_support import apply_support

def main():
    p=argparse.ArgumentParser();p.add_argument('--paving',type=Path,required=True);p.add_argument('--objects',type=Path);p.add_argument('--image',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gt-mask',type=Path);p.add_argument('--conf',type=float,default=.25);p.add_argument('--nms',type=float,default=.7);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    im=ImageOps.exif_transpose(Image.open(a.image)).convert('RGB');im.thumbnail((960,960),Image.Resampling.BILINEAR);rgb=np.asarray(im);bgr=rgb[:,:,::-1].copy()
    pav=SegmentONNX(a.paving,threads=2,expected_classes=1);start=time.perf_counter();ds,ms=pav.predict(bgr,a.conf,a.nms);paving=ms.any(axis=0);p_ms=(time.perf_counter()-start)*1000
    result=dict(paving_pixels=int(paving.sum()),paving_ms=p_ms,paving_instances=ds,objects=[],state='not_run')
    Image.fromarray(paving.astype('uint8')*255).save(a.output/'paving.png')
    if a.gt_mask:
        gt=np.asarray(Image.open(a.gt_mask).convert('L').resize(im.size,Image.Resampling.NEAREST))>=128;tp=int((paving&gt).sum());fp=int((paving&~gt).sum());fn=int((~paving&gt).sum());result['pixel_counts']=dict(tp=tp,fp=fp,fn=fn)
    if a.objects:
        model=SegmentONNX(a.objects,threads=2);start=time.perf_counter();det,mask=model.predict(bgr,a.conf,a.nms);d_ms=(time.perf_counter()-start)*1000
        obj=[dict(index=i,mask_index=i,box=d['xyxy'],confidence=d['confidence'],**{'class':d['label'].replace(' ','_')}) for i,d in enumerate(det)]
        objects=apply_support(obj,mask,paving,mode='boundary-strict')
        state='on' if any(d['overlap_hit'] for d in objects) else 'unknown' if not paving.any() or any(d['contact_status']!='image_base_proxy' for d in objects) else 'off'
        result.update(objects=objects,objects_ms=d_ms,state=state)
        for i,m in enumerate(mask):Image.fromarray(m.astype('uint8')*255).save(a.output/f'object_{i:03d}.png')
    vis=rgb.copy();vis[paving]=(vis[paving]*.65+np.array([0,180,0])*.35).astype('uint8');out=Image.fromarray(vis);draw=ImageDraw.Draw(out)
    for d in result['objects']:
        draw.rectangle(d['box'],outline='red' if d['overlap_hit'] else 'cyan',width=2);draw.text(d['box'][:2],f"{d['class']} {d['confidence']:.2f}",fill='white')
    out.save(a.output/'overlay.jpg');(a.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
    print('State:',result['state'],'paving pixels:',result['paving_pixels'],'objects:',len(result['objects']))
if __name__=='__main__':main()
