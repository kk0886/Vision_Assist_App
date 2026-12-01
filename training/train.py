"""Train a new run using a locally supplied, reviewed dataset; never modifies the base weights."""
import argparse, hashlib, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True,type=Path);p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--device',default='0');a=p.parse_args()
    for f in (a.weights,a.data):
        if not f.is_file(): raise FileNotFoundError(f)
    if a.output.exists(): raise FileExistsError('Choose a new output directory')
    config=json.loads((Path(__file__).with_name('c3_config.json')).read_text(encoding='utf8'))
    a.output.mkdir(parents=True)
    def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    (a.output/'run_config.json').write_text(json.dumps(dict(config=config,weights_sha256=digest(a.weights),dataset_yaml_sha256=digest(a.data)),indent=2),encoding='utf8')
    from ultralytics import YOLO
    YOLO(str(a.weights.resolve())).train(**config,data=str(a.data.resolve()),project=str(a.output.resolve()),name='run',device=a.device)
if __name__=='__main__':main()
