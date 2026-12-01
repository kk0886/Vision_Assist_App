from pathlib import Path
import hashlib, json, argparse

def verify(folder):
    spec=json.loads((folder/'models.json').read_text(encoding='utf8'))
    for key,s in spec.items():
        p=folder/s['asset']; digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=s['sha256']: raise ValueError(f'{key}: SHA-256 mismatch')
        print(key,p.name,digest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,default=Path(__file__).resolve().parents[1]/'android/app/src/main/assets');a=p.parse_args();verify(a.assets)
