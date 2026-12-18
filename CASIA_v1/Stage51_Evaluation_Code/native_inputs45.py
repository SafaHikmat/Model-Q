"""Original-resolution inventory, exact read allowlist, crop/pad and stitching.

No resizing in crop/stitch functions; no Torch dependency. Test metadata may be
checked, but Test image/mask paths never enter the read allowlist.
"""
from collections import Counter
from pathlib import Path, PurePosixPath
import csv
import hashlib
import json
import random
import numpy as np

SIZE, STRIDE = 512, 384
EXPECTED = {'train': {'Authentic':5328, 'Splicing':1106, 'Copy-Move':2403},
            'validation': {'Authentic':656, 'Splicing':152, 'Copy-Move':327},
            'test': {'Authentic':1507, 'Splicing':342, 'Copy-Move':564}}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def identity(row):
    name=row['filename']
    require(name and '/' not in name and '\\' not in name and ':' not in name
            and name not in ('.','..'), 'Unsafe filename')
    require(row['class'] in ('Au','Tp'), 'Unexpected image class')
    return row['class'],name


def safe_path(root, relative):
    # Check split before resolving a path, including existence/stat operations.
    require(isinstance(relative,str) and '\\' not in relative and ':' not in relative,
            'Unexpected manifest path')
    parts=relative.split('/')
    require(len(parts)==3 and parts[0] in ('train','validation') and
            all(p not in ('','.','..') for p in parts), 'Only Train/Validation file paths are allowed')
    root=Path(root).resolve()
    target=root.joinpath(*parts).resolve()
    require(target.is_relative_to(root) and target.relative_to(root).parts==tuple(parts),
            'Path leaves its exact dataset identity')
    return target


def starts(length, size=SIZE, stride=STRIDE):
    require(type(length) is int and length>0 and 0<stride<=size, 'Invalid tiling dimensions')
    if length<=size:return [0]
    out=list(range(0,length-size+1,stride))
    if out[-1]!=length-size:out.append(length-size)
    return out


def boxes(width,height):
    return [(x,y,min(width,SIZE),min(height,SIZE)) for y in starts(height) for x in starts(width)]


def crop_box(width,height,name,epoch,seed=2026):
    require(width>0 and height>0 and type(epoch) is int and epoch>=1, 'Invalid crop request')
    token=hashlib.sha256(f'native45:{seed}:{epoch}:{name}'.encode('utf-8')).digest()
    rng=random.Random(int.from_bytes(token,'big'))
    return rng.randint(0,max(width-SIZE,0)),rng.randint(0,max(height-SIZE,0)),min(width,SIZE),min(height,SIZE)


def make_patch(image,binary,box):
    require(image.ndim==3 and image.shape[2]==3 and binary.shape==image.shape[:2],
            'Image/mask shape mismatch')
    require(image.dtype==np.uint8 and binary.dtype==np.uint8 and np.isin(binary,(0,255)).all(),
            'Expected uint8 RGB and binary 0/255 mask')
    x,y,w,h=box
    require(all(type(v) is int for v in box) and 0<w<=SIZE and 0<h<=SIZE and
            0<=x<=image.shape[1]-w and 0<=y<=image.shape[0]-h,'Crop box leaves image')
    top,left=(SIZE-h)//2,(SIZE-w)//2
    patch=np.zeros((SIZE,SIZE,3),np.uint8)
    mask=np.zeros((SIZE,SIZE),np.uint8)
    valid=np.zeros((SIZE,SIZE),np.uint8)
    patch[top:top+h,left:left+w]=image[y:y+h,x:x+w]
    mask[top:top+h,left:left+w]=binary[y:y+h,x:x+w]
    valid[top:top+h,left:left+w]=1
    require(int(valid.sum())==w*h and not patch[valid==0].any() and not mask[valid==0].any(),
            'Native padding invariant failed')
    return patch,mask,valid


def stitch(width,height,grid,tile_values):
    require(len(grid)==len(tile_values)>0,'Tiling inventory mismatch')
    total=np.zeros((height,width),np.float32)
    count=np.zeros((height,width),np.int32)
    for (x,y,w,h),values in zip(grid,tile_values):
        require(values.shape==(SIZE,SIZE) and np.isfinite(values).all(),'Invalid tile output')
        top,left=(SIZE-h)//2,(SIZE-w)//2
        total[y:y+h,x:x+w]+=values[top:top+h,left:left+w]
        count[y:y+h,x:x+w]+=1
    require((count>0).all(),'Validation grid leaves uncovered pixels')
    return total/count.astype(np.float32)


def load_inventory(frozen,materialized,geometry,checksums,expected=EXPECTED):
    frozen=list(frozen);materialized=list(materialized);geometry=list(geometry)
    base={identity(r):r for r in frozen};native={identity(r):r for r in materialized}
    require(len(base)==len(frozen)==len(native)==len(materialized) and set(base)==set(native),
            'Retained identities changed or duplicate manifest rows')
    geo={identity(r):r for r in geometry}
    require(len(geo)==len(geometry),'Duplicate geometry record')
    checksum_map={r['path']:r for r in checksums}
    require(len(checksum_map)==len(checksums),'Duplicate checksum entry')
    counts={s:Counter() for s in expected};included=[];metadata_file_paths=set()
    for key,row in native.items():
        b=base[key];label,name=key;split=row['split'];kind=row['tamper_type']
        require(split in expected and split==b['split'] and kind==b['tamper_type'],
                'Original split/type differs from frozen v2: '+name)
        for field in ('canonical_ids','target_category','format','record_index'):
            if field in b:require(row.get(field)==b[field],'Original manifest field changed: '+field)
        require((label=='Au')==(kind=='Authentic') and kind in ('Authentic','Splicing','Copy-Move'),
                'Invalid class/type')
        if label=='Tp':
            inferred='Copy-Move' if name.startswith('Tp_S_') else 'Splicing' if name.startswith('Tp_D_') else None
            require(inferred==kind,'Filename manipulation code disagrees with frozen type: '+name)
        counts[split][kind]+=1
        image_rel=f'{split}/{label}/{name}'
        mask_rel=f'{split}/GT_binary/{Path(name).stem}_gt.png' if label=='Tp' else ''
        require(row['image_path']==image_rel and row['mask_path']==mask_rel,'Unexpected native materialized path')
        for rel,file_kind in ((image_rel,'image'),(mask_rel,'mask')):
            if not rel:continue
            require(rel not in metadata_file_paths,'Repeated materialized destination')
            metadata_file_paths.add(rel)
            rec=checksum_map.get(rel)
            require(rec is not None and rec['kind']==file_kind and len(rec['output_sha256'])==64,
                    'Missing original file checksum: '+rel)
            require(all(c in '0123456789abcdef' for c in rec['output_sha256']), 'Invalid SHA-256')
            if file_kind=='image':require(rec['source_sha256']==rec['output_sha256'],'Original image bytes were re-encoded')
        # Test image/mask paths are metadata strings only. No resolve/stat/decode.
        if split=='test':continue
        g=geo[key];w,h=int(row['original_width']),int(row['original_height'])
        require(w>0 and h>0 and w==int(g['original_width']) and h==int(g['original_height']),
                'Native dimensions disagree with geometry: '+name)
        require(g['status']=='PASSED' and g['processed_shape_ok']=='True' and g['image_pixel_match']=='True',
                'Unverified 512 image geometry')
        if label=='Tp':require(g['gt_pixel_match']==g['binary_pixel_match']=='True','Unverified mask geometry')
        longest=max(w,h)
        included.append({**row,'original_width':w,'original_height':h,
                         'resize_class':'upscaled' if longest<SIZE else 'downscaled' if longest>SIZE else 'same_scale',
                         'native_grid_tiles':len(boxes(w,h)),'_geometry':g,
                         '_image_sha256':checksum_map[image_rel]['output_sha256'],
                         '_mask_sha256':checksum_map[mask_rel]['output_sha256'] if mask_rel else ''})
    require(all(dict(counts[s])==expected[s] for s in expected),'Frozen split counts changed')
    require(set(checksum_map)==metadata_file_paths,'Original checksums contain missing/unlisted image/mask paths')
    return sorted(included,key=lambda r:(r['split'],r['class'],r['filename'])),{k:dict(v) for k,v in counts.items()}


def sample_rows(rows,per_cell=4):
    selected={}
    for split in ('train','validation'):
        for category in ('Authentic','Splicing','Copy-Move'):
            for scale in ('upscaled','downscaled','same_scale'):
                cell=[r for r in rows if r['split']==split and r['tamper_type']==category and r['resize_class']==scale]
                cell.sort(key=lambda r:(r['original_width']*r['original_height'],r['filename']))
                if not cell:continue
                order=[cell[0],cell[-1]]+sorted(cell,key=lambda r:hashlib.sha256(('native45:'+r['filename']).encode()).hexdigest())
                chosen={}
                for r in order:
                    chosen[identity(r)]=r
                    if len(chosen)>=min(per_cell,len(cell)):break
                selected.update({(split,*k):v for k,v in chosen.items()})
    return sorted(selected.values(),key=lambda r:(r['split'],r['tamper_type'],r['filename']))


class ReadAudit:
    def __init__(self,rows,native_root,processed_root,folder):
        self.allowed={};self.counts=Counter();self.blocked=[]
        for r in rows:
            require(r['split'] in ('train','validation'),'Test row cannot enter file allowlist')
            processed_image=f"{r['split']}/{r['class']}/{Path(r['filename']).stem}.png"
            processed_masks=(f"{r['split']}/GT_binary/{Path(r['filename']).stem}.png",
                             f"{r['split']}/GT_binary/{Path(r['filename']).stem}_gt.png")
            # Processed path is supplied by its independently pinned materialized manifest.
            candidates=[(native_root,r['image_path'],'native','image',r['_image_sha256'])]
            if r['mask_path']:candidates.append((native_root,r['mask_path'],'native','mask',r['_mask_sha256']))
            if '_processed' in r:
                q=r['_processed']
                require(q['image_path']==processed_image and (not r['mask_path'] or q['mask_path'] in processed_masks),
                        'Wrong frozen512 path identity')
                candidates.append((processed_root,q['image_path'],'processed512','image',None))
                if q['mask_path']:candidates.append((processed_root,q['mask_path'],'processed512','mask',None))
            for root,rel,representation,kind,digest in candidates:
                path=safe_path(root,rel)
                require(path not in self.allowed,'Aliased/repeated image/mask path')
                self.allowed[path]=(r['split'],representation,kind,digest)
        self.stream=(Path(folder)/'image_mask_read_audit.csv').open('w',encoding='utf-8-sig',newline='')
        self.writer=csv.DictWriter(self.stream,fieldnames=('path','split','representation','kind','bytes_read','sha256','decoded','error'))
        self.writer.writeheader()

    def decode(self,path,flag,cv2):
        path=Path(path).resolve()
        if path not in self.allowed:
            self.blocked.append(str(path))
            raise RuntimeError('Blocked unlisted image/mask byte read: '+str(path))
        split,representation,kind,expected=self.allowed[path]
        entry=dict(path=str(path),split=split,representation=representation,kind=kind,
                   bytes_read=0,sha256='',decoded=False,error='')
        self.counts[(split,representation,kind,'attempts')]+=1
        try:
            blob=path.read_bytes();digest=hashlib.sha256(blob).hexdigest()
            entry.update(bytes_read=len(blob),sha256=digest)
            require(expected is None or digest==expected,'Native bytes changed since original materialization: '+str(path))
            array=cv2.imdecode(np.frombuffer(blob,np.uint8),flag)
            require(array is not None and array.dtype==np.uint8,'Cannot decode uint8 input')
            entry['decoded']=True;self.counts[(split,representation,kind,'successes')]+=1
            return array
        except BaseException as error:
            entry['error']=str(error);raise
        finally:
            self.writer.writerow(entry);self.stream.flush()

    def summary(self):
        return {'scope':'Image/mask byte reads issued by this program through its exact Train/Validation allowlist; not process-wide monitoring',
                'counts':[dict(split=k[0],representation=k[1],kind=k[2],event=k[3],count=v) for k,v in sorted(self.counts.items())],
                'blocked_requests':self.blocked,'test_image_mask_bytes_read':0,
                'test_paths_in_read_allowlist':0}

    def close(self):self.stream.close()
