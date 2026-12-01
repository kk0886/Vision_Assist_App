# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone fixed-vocabulary YOLOE-26 segmentation: NumPy/OpenCV/ONNX Runtime only.

Supports the project's static one2many exports, class-agnostic NMS and native masks.
The coordinate and mask conventions follow the export profile (AGPL model provenance
and original Ultralytics implementation are documented in the accompanying README).
"""
import argparse,ast,json,math,sys,time
from pathlib import Path
import cv2,numpy as np

def letterbox(bgr,shape):
    h,w=bgr.shape[:2];ih,iw=shape;gain=min(ih/h,iw/w);nw,nh=round(w*gain),round(h*gain);dw,dh=(iw-nw)/2,(ih-nh)/2
    resized=cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_LINEAR) if (nw,nh)!=(w,h) else bgr
    padded=cv2.copyMakeBorder(resized,round(dh-.1),round(dh+.1),round(dw-.1),round(dw+.1),cv2.BORDER_CONSTANT,value=(114,114,114))
    return np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255

def nms(boxes,scores,threshold=.7,max_det=300):
    order=np.argsort(-scores,kind='stable');keep=[]
    while len(order) and len(keep)<max_det:
        i=int(order[0]);keep.append(i);rest=order[1:]
        if not len(rest):break
        lo=np.maximum(boxes[i,:2],boxes[rest,:2]);hi=np.minimum(boxes[i,2:],boxes[rest,2:]);inter=np.maximum(hi-lo,0).prod(axis=1);area=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(axis=1);overlap=inter/np.maximum(area[i]+area[rest]-inter,1e-9);order=rest[overlap<=threshold]
    return np.array(keep,dtype=np.int64)

def restore_boxes(boxes,input_shape,original_shape):
    ih,iw=input_shape;h,w=original_shape;gain=min(ih/h,iw/w);px=round((iw-round(w*gain))/2-.1);py=round((ih-round(h*gain))/2-.1);boxes=boxes.copy();boxes-=np.array([px,py,px,py],np.float32);boxes/=gain;boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,w);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,h);return boxes

def native_masks(proto,coefficients,boxes,shape):
    h,w=shape;c,mh,mw=proto.shape;gain=min(4*mh/h,4*mw/w);pad=(4*mh-round(h*gain))|(4*mw-round(w*gain));factor=4//math.gcd(4,pad|pad//2);result=[]
    for coeff,box in zip(coefficients,boxes):
        logits=(coeff@proto.reshape(c,-1)).reshape(mh,mw)
        if factor>1:logits=cv2.resize(logits,(mw*factor,mh*factor),interpolation=cv2.INTER_LINEAR)
        lh,lw=logits.shape;g=min(lh/h,lw/w);left=round((lw-round(w*g))/2-.1);top=round((lh-round(h*g))/2-.1);cropped=logits[top:top+round(h*g),left:left+round(w*g)]
        full=cv2.resize(cropped,(w,h),interpolation=cv2.INTER_LINEAR)>0
        full&=(np.arange(w)[None,:]>=box[0])&(np.arange(w)[None,:]<box[2]);full&=(np.arange(h)[:,None]>=box[1])&(np.arange(h)[:,None]<box[3]);result.append(full.astype(np.uint8))
    return np.stack(result) if result else np.empty((0,h,w),np.uint8)

class SegmentONNX:
    def __init__(self,path,threads=4,expected_classes=None):
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider']);inp=self.session.get_inputs()[0];self.input_name=inp.name;self.shape=tuple(inp.shape[2:]);meta=self.session.get_modelmeta().custom_metadata_map
        if inp.shape[:2]!=[1,3] or any(type(x) is not int for x in self.shape):raise ValueError('Expected static batch=1, three RGB channels')
        if meta.get('end2end')!='False':raise ValueError('Only project one2many export supported')
        names=ast.literal_eval(meta['names']);self.names={int(k):v for k,v in names.items()};self.nc=len(names)
        if expected_classes is not None and self.nc!=expected_classes:raise ValueError('Unexpected model class count')
        labels_path=Path(path).parent/'classes_zh.json';self.zh={}
        if labels_path.exists():
            labels=json.loads(labels_path.read_text(encoding='utf-8'))
            if any(self.names.get(c['id'])!=c['en'] for c in labels):raise ValueError('Chinese class map does not match model')
            self.zh={c['id']:c['zh'] for c in labels}
    def predict(self,bgr,conf=.25,iou=.7):
        if bgr is None or bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8:raise ValueError('Expected uint8 BGR image')
        if not 0<=conf<=1 or not 0<=iou<=1:raise ValueError('Invalid threshold')
        raw=self.session.run(None,{self.input_name:letterbox(bgr,self.shape)})
        if len(raw)!=2 or raw[0].ndim!=3 or raw[1].ndim!=4:raise ValueError('Unexpected export output layout')
        pred=raw[0][0].T;proto=raw[1][0]
        if (proto.shape[1]*4,proto.shape[2]*4)!=self.shape:raise ValueError('Expected project stride-4 prototypes')
        if pred.shape[1]!=4+self.nc+proto.shape[0]:raise ValueError('Invalid channel layout')
        scores=pred[:,4:4+self.nc];classes=scores.argmax(axis=1);confidence=scores.max(axis=1);select=confidence>conf;pred=pred[select];classes=classes[select];confidence=confidence[select]
        xywh=pred[:,:4];boxes=np.concatenate([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2],axis=1);keep=nms(boxes,confidence,iou);boxes=restore_boxes(boxes[keep],self.shape,bgr.shape[:2]);masks=native_masks(proto,pred[keep,4+self.nc:],boxes,bgr.shape[:2]);valid=masks.any(axis=(1,2));boxes=boxes[valid];masks=masks[valid];classes=classes[keep][valid];confidence=confidence[keep][valid]
        return [dict(class_id=int(cl),label=self.names[int(cl)],label_zh=self.zh.get(int(cl),self.names[int(cl)]),confidence=float(score),xyxy=box.tolist()) for cl,score,box in zip(classes,confidence,boxes)],masks

class ObstacleONNX(SegmentONNX):
    def __init__(self,path,threads=4):super().__init__(path,threads,expected_classes=14)
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--image',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    cv2.setNumThreads(1);model=ObstacleONNX(a.model);im=cv2.imread(str(a.image));t=time.perf_counter();boxes,masks=model.predict(im);elapsed=time.perf_counter()-t;a.output.mkdir(parents=True)
    for i,mask in enumerate(masks):cv2.imwrite(str(a.output/f'mask_{i:03d}.png'),mask*255)
    for b in boxes:
        bb=list(map(int,b['xyxy']));cv2.rectangle(im,tuple(bb[:2]),tuple(bb[2:]),(255,100,0),2);cv2.putText(im,b['label'],(max(0,bb[0]),max(16,bb[1]-5)),0,.5,(255,100,0),1)
    cv2.imwrite(str(a.output/'boxed.jpg'),im);result=dict(boxes=boxes,wall_s=elapsed,input_shape=model.shape,torch_imported='torch' in sys.modules,ultralytics_imported='ultralytics' in sys.modules,paid_calls=0)
    (a.output/'predictions.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
