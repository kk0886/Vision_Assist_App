"""Export the experimental 23-class vocabulary using explicitly supplied local weights and encoder."""
from pathlib import Path
import argparse,json

LABELS=['person','bicycle','motorcycle','car','bus','truck','traffic cone','short traffic bollard','cardboard box','bag','trash can','chair','dog','wheelchair','railing','table','freestanding signboard','stroller','suitcase','shopping cart','electric scooter','construction barrier','flower pot']
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--text-encoder',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    for path in (a.base,a.text_encoder):
        if not path.is_file():raise FileNotFoundError(path)
    a.output.mkdir(parents=True,exist_ok=False)
    import torch
    from ultralytics import YOLOE
    from ultralytics.nn.text_model import MobileCLIPTS
    base=YOLOE(str(a.base.resolve()));base.model.to('cpu').eval();base.model.clip_model=MobileCLIPTS(torch.device('cpu'),weight=str(a.text_encoder.resolve()));pe=base.model.get_text_pe(LABELS,cache_clip_model=True);base.set_classes(LABELS,pe);base.model.clip_model=None;base.model.model[-1].end2end=False
    pt=a.output/'D2_prompt23.pt';base.save(str(pt));YOLOE(str(pt)).export(format='onnx',imgsz=(640,384),device='cpu',dynamic=False,simplify=False,opset=17,end2end=False);(a.output/'labels.json').write_text(json.dumps(LABELS,indent=2),encoding='utf8')
if __name__=='__main__':main()
