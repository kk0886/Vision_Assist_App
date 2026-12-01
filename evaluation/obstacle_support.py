"""Shared names and conservative image-support policies; no physical distance estimate."""
from contact_geometry import mask_base_contact,mask_base_boundary_geometry

LABELS={'person':'行人','bicycle':'自行车','motorcycle':'摩托车','car':'汽车','bus':'公交车','truck':'货车','traffic_cone':'交通锥','bollard':'路桩','cardboard_box':'纸箱','bag':'包','trash_can':'垃圾桶','chair':'椅子','dog':'狗','wheelchair':'轮椅'}
LABELS.update(pole='杆柱',traffic_delineator='警示柱',spherical_bollard='球形路桩',tricycle='三轮车')

def carried_support_unknown(candidate,candidates):
    if candidate['class'] not in ['bag','cardboard_box']:return False
    b=candidate['box'];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
    return any(p['class']=='person' and p['box'][0]<=cx<=p['box'][2] and p['box'][1]<=cy<=p['box'][3]
               and b[3]<p['box'][3]-.15*(p['box'][3]-p['box'][1]) for p in candidates)

def apply_support(candidates,masks,paving,mode='boundary'):
    import copy
    result=copy.deepcopy(candidates);high=[c for c in result if c['confidence']>=.25]
    for c in result:
        c['label_zh']=LABELS.get(c['class'],'物体')
        if c['confidence']<.25:
            c.update(contact_score=None,contact_status='tracking_only_low_confidence',overlap_hit=False);continue
        score=None;status='unknown';geometry=None
        if paving.any() and c['mask_index']>=0:
            mask=masks[c['mask_index']]
            if mode=='boundary-strict' and mask[-1].any():
                # A 99th-percentile base can hide bottom-edge pixels. Support below a clipped mask is unobserved.
                status='clipped_base_support_unknown'
            elif mode in ('boundary','boundary-strict'):
                geometry=mask_base_boundary_geometry(mask,paving)
                if geometry is not None:
                    score=geometry['core_fraction'];status='boundary_support_unknown' if score<.2 and geometry['near_fraction']>=.2 else 'image_base_proxy'
            else:
                score=mask_base_contact(mask,paving);status='image_base_proxy' if score is not None else 'unknown'
        if carried_support_unknown(c,high):status='possibly_carried_support_unknown'
        c.update(contact_score=score,contact_status=status,base_geometry=geometry,overlap_hit=bool(status=='image_base_proxy' and score is not None and score>=.2))
    return result
