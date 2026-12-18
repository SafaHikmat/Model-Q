"""Native patches and fixed candidate inference rules; NumPy only, no GPU."""
import hashlib
import json
from pathlib import Path
import numpy as np
import native_inputs45 as native


def row_key(row):
    native.require(row['split'] in ('train','validation'),'Test pixels are excluded')
    return row['split'],*native.identity(row)


def patch_label(mask,valid):
    native.require(mask.shape==valid.shape and np.isin(mask,(0,255)).all() and
                   np.isin(valid,(0,1)).all() and valid.any(),'Invalid mask/valid arrays')
    native.require(not mask[valid==0].any(),'GT cannot extend into padding')
    return int(np.any((mask>0)&(valid>0)))


def augment_arrays(patch,mask,valid,name,epoch,seed):
    # The diagnostic transform is shared across arms and acts on all three arrays.
    token=hashlib.sha256(f'native46:{seed}:{epoch}:{name}'.encode()).digest()
    turns,flip=token[0]%4,token[1]%2
    result=[]
    for array in (patch,mask,valid):
        value=np.rot90(array,turns,axes=(0,1))
        if flip:value=np.flip(value,axis=1)
        result.append(np.ascontiguousarray(value))
    return (*result,turns,flip)


def make_train_patch(row,rgb,binary,epoch=1,seed=2026):
    native.require(row['split']=='train','Optimizer input must come from Train only')
    w,h=row['original_width'],row['original_height']
    box=native.crop_box(w,h,row['filename'],epoch,seed)
    patch,mask,valid=native.make_patch(rgb,binary,box)
    before=patch_label(mask,valid)
    patch,mask,valid,turns,flip=augment_arrays(patch,mask,valid,row['filename'],epoch,seed)
    native.require(patch_label(mask,valid)==before,'Augmentation changed the patch label')
    return {'image':patch,'mask':mask,'valid_mask':valid,'label':before,
            'filename':row['filename'],'split':'train','box':box,'rotation90':turns,'flip':flip,
            'parent_label':int(row['class']=='Tp')}


def aggregate_detection(tile_logits):
    values=np.asarray(tile_logits,dtype=np.float64)
    native.require(values.ndim==1 and values.size>0 and np.isfinite(values).all(),
                   'Invalid image-level detection aggregation')
    # Fixed a priori candidate: at least one tampered tile implies a tampered image.
    return float(values.max())


def stable_sigmoid(values):
    values=np.asarray(values,dtype=np.float32)
    native.require(np.isfinite(values).all(),'Nonfinite logits')
    out=np.empty_like(values);positive=values>=0
    out[positive]=1/(1+np.exp(-values[positive]))
    exp=np.exp(values[~positive]);out[~positive]=exp/(1+exp)
    return out


def common_native_projection(logits,g,cv2):
    """Future 512 comparator: unpad logits then bilinear-resample to native GT.

    This does not resize GT or claim recovered image detail. Native model outputs
    are already on native GT geometry and need no such projection.
    """
    native.require(logits.shape==(512,512) and np.isfinite(logits).all(),'Invalid 512 logits')
    top,left=int(g['pad_top']),int(g['pad_left'])
    rh,rw=int(g['resized_height']),int(g['resized_width'])
    h,w=int(g['original_height']),int(g['original_width'])
    native.require(min(w,h,rw,rh)>0 and 0<=top<=512-rh and 0<=left<=512-rw,'Invalid evaluation geometry')
    return cv2.resize(logits[top:top+rh,left:left+rw],(w,h),interpolation=cv2.INTER_LINEAR)


def tensor_batch(items,torch,device):
    native.require(bool(items) and all(x['split']=='train' for x in items),
                   'Only Train patches may enter the optimizer')
    images=np.stack([x['image'].transpose(2,0,1) for x in items]).astype(np.float32)/255
    masks=np.stack([x['mask'][None] for x in items]).astype(np.float32)/255
    valids=np.stack([x['valid_mask'][None] for x in items]).astype(np.float32)
    labels=np.array([x['label'] for x in items],dtype=np.float32)
    return tuple(torch.from_numpy(x).to(device) for x in (images,masks,labels,valids))


def protocol():
    return {
      'purpose':'PRE-FINAL46 engineering candidate; no trained performance or final protocol claim',
      'input':'original uint8 RGB, uniform crop up to512, centered black padding, no resampling',
      'assignment':'same frozen v2 parent-image Train/Validation/Test assignment',
      'training_candidate':{'patches_per_parent_per_epoch':1,'crop_coordinates':'uniform, deterministic seed/epoch/filename; never GT-guided',
        'patch_label':'1 iff valid crop GT contains at least one positive pixel; otherwise0',
        'augmentation':'shared dihedral transform of RGB, GT and valid mask',
        'updates_per_epoch_at_batch8':1105,'initialization':'fixed untrained-on-CASIA initial13/38 from2026',
        'native_pair_controls':'same order, coordinates, transformations and training seed for RGB vs RGB+SRM'},
      'validation_candidate':{'grid_size':512,'stride':384,'full_image_coverage':True,
        'mask_aggregation':'uniform mean of unpadded tile logits in original coordinates, sigmoid AFTER stitching',
        'detection_aggregation':'maximum tile detection logit, sigmoid AFTER max; no global resized image score',
        'pixel_GT':'original binary GT; every original pixel is valid',
        'threshold':'to be selected on full Validation only after training; not selected by stage46',
        'no_TTA_in_engineering':True},
      'future_fair_512_comparison':{'common_primary_geometry':'original binary GT for both representations',
        '512_prediction':'unpad raw512 logits, bilinear-resample logits to original GT, then sigmoid',
        'threshold':'each declared model/policy calibrated on Validation in this same common geometry',
        'legacy_512_scores':'supplementary; existing512 macroF1 cannot be treated as a direct native-GT comparison'},
      'limits':['One uniform crop can omit a parent tampering region; track positive crop counts',
        'Tiles can separate Copy-Move source and target',
        'Max detection score can depend on tile count; assess by image size/tile count',
        'A crop-based native branch changes context and sampling, in addition to removing resize',
        'Serial cached probes do not measure full loader, threaded prefetch, metrics or checkpoint time',
        'Engineering updates discarded; no Test image/mask bytes allowed; no full training in this script']}
