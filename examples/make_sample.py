"""Generate a fully synthetic visual smoke-test image; not empirical evidence."""
from pathlib import Path
import argparse
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
a.output.parent.mkdir(parents=True,exist_ok=True)
im=Image.new('RGB',(480,640),(155,155,155));d=ImageDraw.Draw(im)
d.polygon([(220,100),(257,100),(330,640),(135,640)],fill=(222,193,57))
for x in range(155,320,23):d.line((240+(x-240)*.15,110,x,640),fill=(155,130,30),width=3)
d.polygon([(265,305),(285,380),(245,380)],fill=(220,70,30));d.rectangle((240,377,290,384),fill=(50,50,50))
im.save(a.output,quality=95)
