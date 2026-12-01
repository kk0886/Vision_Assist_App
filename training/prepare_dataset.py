"""Build a split-preserving segmentation dataset from an explicitly reviewed CSV manifest.

CSV columns: id,image,label,group,split,negative,repeat. Paths are relative to CSV.
Only reviewed negative images may have an empty label; positives need nonempty polygons.
"""
from pathlib import Path
import argparse,csv,hashlib,shutil,json
from PIL import Image,ImageOps

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();base=a.manifest.resolve().parent
    rr=list(csv.DictReader(a.manifest.open(encoding='utf-8-sig'))); assert rr
    groups={};hashes={};ids=set();verified=[]
    for r in rr:
        ident=r['id'];group=r['group'];split=r['split'];negative=r['negative'].lower()=='true';repeat=int(r['repeat'] or 1)
        assert ident.isascii() and ident.replace('_','').replace('-','').isalnum() and ident not in ids and group and split in ('train','val','test') and repeat>=1
        ids.add(ident);assert group not in groups or groups[group]==split,'group leakage';groups[group]=split
        src=(base/r['image']).resolve();sha=hashlib.sha256(src.read_bytes()).hexdigest();assert sha not in hashes,'duplicate source image';hashes[sha]=split
        if negative: contents='';assert not r['label'],'negative labels must be explicitly empty'
        else:
            contents=(base/r['label']).read_text(encoding='utf8');assert contents.strip(),'positive must have polygons'
            for line in contents.strip().splitlines():
                v=line.split();assert len(v)>=7 and len(v)%2==1 and v[0]=='0' and all(0<=float(x)<=1 for x in v[1:])
        verified.append((r,src,sha,contents,repeat))
    out.mkdir(parents=True,exist_ok=False)
    train=[];manifest=[]
    for split in ('train','val','test'):
        (out/'images'/split).mkdir(parents=True);(out/'labels'/split).mkdir(parents=True)
    for r,src,sha,contents,repeat in verified:
        split=r['split'];dest=out/'images'/split/(r['id']+'.jpg');label=out/'labels'/split/(r['id']+'.txt')
        im=ImageOps.exif_transpose(Image.open(src)).convert('RGB');im.thumbnail((960,960),Image.Resampling.BILINEAR);im.save(dest,quality=95);label.write_text(contents,encoding='utf8')
        if split=='train':train.extend([dest.as_posix()]*repeat)
        manifest.append(dict(id=r['id'],group=r['group'],split=split,source_sha256=sha,negative=r['negative'],repeat=repeat))
    (out/'train.txt').write_text('\n'.join(train)+'\n',encoding='utf8');(out/'data.yaml').write_text("path: '"+out.as_posix()+"'\ntrain: train.txt\nval: images/val\ntest: images/test\nnames:\n  0: tactile_paving\n",encoding='utf8');(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
if __name__=='__main__':main()
