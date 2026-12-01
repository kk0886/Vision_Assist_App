"""Compute group-aware mask and target-point metrics on a locally authorized manifest."""
from pathlib import Path
import argparse,json,time
from PIL import Image,ImageOps
import numpy as np
from onnx_obstacles import SegmentONNX
from obstacle_support import apply_support

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path);p.add_argument('--paving',required=True,type=Path);p.add_argument('--objects',type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--conf',type=float,default=.25);p.add_argument('--nms',type=float,default=.7);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    cases=json.loads(a.manifest.read_text(encoding='utf8'));base=a.manifest.resolve().parent;groups={}
    for r in cases:
        group=r['group'];split=r['split'];assert group not in groups or groups[group]==split,'group leakage';groups[group]=split
    seg=SegmentONNX(a.paving,threads=2,expected_classes=1);det=SegmentONNX(a.objects,threads=2) if a.objects else None;rows=[];targets=[]
    for r in cases:
        im=ImageOps.exif_transpose(Image.open(base/r['image'])).convert('RGB');im.thumbnail((960,960),Image.Resampling.BILINEAR);rgb=np.asarray(im);bgr=rgb[:,:,::-1].copy();start=time.perf_counter();_,mask=seg.predict(bgr,a.conf,a.nms);m=mask.any(axis=0);row=dict(id=r['id'],group=r['group'],split=r['split'],present=r['tactile_present'],predicted_pixels=int(m.sum()),total=m.size,paving_ms=(time.perf_counter()-start)*1000)
        if r.get('gt_mask'):
            gt=np.asarray(Image.open(base/r['gt_mask']).convert('L').resize(im.size,Image.Resampling.NEAREST))>=128;row.update(tp=int((m&gt).sum()),fp=int((m&~gt).sum()),fn=int((~m&gt).sum()))
        if det:
            start=time.perf_counter();ds,ms=det.predict(bgr,a.conf,a.nms);row['objects_ms']=(time.perf_counter()-start)*1000;obj=[dict(index=i,mask_index=i,box=d['xyxy'],confidence=d['confidence'],**{'class':d['label'].replace(' ','_')}) for i,d in enumerate(ds)];obj=apply_support(obj,ms,m,mode='boundary-strict')
            for t in r.get('targets',[]):
                x,y=t['point'][0]*im.width,t['point'][1]*im.height;hits=[d for d in obj if d['box'][0]<=x<=d['box'][2] and d['box'][1]<=y<=d['box'][3]];best=max(hits,key=lambda d:d['confidence'],default=None);pred='missed' if best is None else 'on' if best['overlap_hit'] else 'off' if best['contact_status']=='image_base_proxy' else 'unknown';targets.append(dict(id=t['id'],split=r['split'],group=r['group'],any_match=bool(hits),class_match=any(d['class']==t['label'].replace(' ','_') for d in hits),truth=t.get('occupancy'),pred=pred))
        rows.append(row)
    summary={}
    for split in sorted({r['split'] for r in rows}):
        rr=[r for r in rows if r['split']==split];n=[r for r in rr if r['present'] is False];pos=[r for r in rr if r['present'] is True];pixel=[r for r in rr if 'tp' in r];tp,fp,fn=[sum(r[k] for r in pixel) for k in ('tp','fp','fn')];tt=[t for t in targets if t['split']==split];known=[t for t in tt if t['truth'] in ('on','off')];ot=sum(t['truth']=='on' and t['pred']=='on' for t in known);of=sum(t['truth']=='off' and t['pred']=='on' for t in known);on=sum(t['truth']=='on' and t['pred']!='on' for t in known);ratio=lambda x,y:x/y if y else None
        summary[split]=dict(n=len(rr),groups=len({r['group'] for r in rr}),negative_n=len(n),fp_frames=sum(r['predicted_pixels']>0 for r in n),negative_area=ratio(sum(r['predicted_pixels'] for r in n),sum(r['total'] for r in n)),positive_n=len(pos),complete_miss=sum(r['predicted_pixels']==0 for r in pos),pixel_precision=ratio(tp,tp+fp),pixel_recall=ratio(tp,tp+fn),pixel_iou=ratio(tp,tp+fp+fn),target_points=len(tt),point_any=sum(t['any_match'] for t in tt),point_class=sum(t['class_match'] for t in tt),occupancy_tp=ot,occupancy_fp=of,occupancy_fn_effective=on,occupancy_precision=ratio(ot,ot+of),occupancy_recall=ratio(ot,ot+on),occupancy_f1=ratio(2*ot,2*ot+of+on))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(summary=summary,images=rows,targets=targets),ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
