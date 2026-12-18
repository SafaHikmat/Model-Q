"""CPU contracts for comparison on original binary GT. No Torch dependency."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import os
import statistics
import threading
import numpy as np
import native_inputs45 as native
import native46_inputs as inputs
import f1_tools_512 as tools


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)


def write_csv(path,rows):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');native.require(bool(rows),'Empty report table')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def write_npz(path,arrays):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def validate_source_summary(entry,summary):
    cfg=summary.get('config',{});freeze=summary.get('freeze_policy',{})
    native.require(summary.get('status')==entry['expected_status'] and cfg.get('smoke') is False and
      cfg.get('seed')==entry['training_seed'] and cfg.get('arm')==entry['expected_arm'] and
      summary.get('best_epoch')==entry['best_epoch'],'Wrong source run identity: '+entry['id'])
    native.require(freeze.get('valid') is True and freeze.get('smoke_only') is False and
      freeze.get('checkpoint')=='best_checkpoint.pt' and freeze.get('checkpoint_sha256')==entry['checkpoint_sha256'] and
      freeze.get('epoch')==entry['best_epoch'],'Wrong frozen checkpoint: '+entry['id'])
    native.require(not freeze.get('uses_flip_tta_at_prediction',False) and not freeze.get('uses_TTA',False),
                   'Only the predeclared plain EMA policies are included')
    native.require(freeze.get('uses_ema_weights') is True,'Expected EMA frozen policy')
    for key,value in entry['expected_primary_metrics'].items():
        native.require(abs(float(summary['validation_plain'][key])-value)<1e-12,'Source metrics changed: '+entry['id']+'/'+key)
    native.require(abs(float(freeze['threshold'])-entry['expected_primary_metrics']['threshold_constrained'])<1e-12,
                   'Source frozen threshold differs')


def candidate_reports(root,entry):
    root=Path(root)
    if entry['representation']=='resized512':
        base=root/('32_ResNet18_F1_Recipe_512' if entry['model']=='rgb' else '39_ResNet18_RGB_SRM_Recipe_512')/'reports'
        return sorted(base.glob('*/summary.json'))
    bases=[]
    for original in (root/'اصلي',root):
        if entry['training_seed']==2026:bases.append(original/'47_Original_RGB_SRM_Train/reports')
        else:bases.append(original/'48_Original_Repeats_2027_2028'/f"Seed_{entry['training_seed']}"/'reports')
    return sorted({p for base in bases for p in base.glob('native47_FULL_*/'+entry['model']+'/summary.json')})


def resolve_report(root,entry,override=''):
    paths=[Path(override)/'summary.json'] if override else candidate_reports(root,entry)
    matches=[]
    for path in paths:
        if not path.is_file():continue
        value=read_json(path)
        if value.get('freeze_policy',{}).get('checkpoint_sha256')!=entry['checkpoint_sha256']:continue
        validate_source_summary(entry,value);matches.append((path,value))
    native.require(bool(matches),'Missing exact completed report: '+entry['id']+
                   '. Set REPORT_OVERRIDES for this id to the original report/arm folder.')
    path,value=matches[0]
    checkpoint=path.parent/'best_checkpoint.pt';hist=path.parent/'best_validation_histograms.npz'
    policy=path.parent/'freeze_policy.json'
    native.require(policy.is_file() and read_json(policy)==value['freeze_policy'],'Source freeze_policy.json differs from completed summary')
    native.require(checkpoint.is_file() and native.sha256(checkpoint)==entry['checkpoint_sha256'],
                   'Missing/changed frozen best_checkpoint.pt: '+str(checkpoint))
    native.require(hist.is_file(),'Missing saved Validation histogram: '+str(hist))
    expected=value.get('histograms_sha256') or entry.get('histograms_sha256')
    if expected:native.require(native.sha256(hist)==expected,'Saved source histogram changed: '+str(hist))
    return {'summary_path':path,'summary':value,'checkpoint':checkpoint,'histogram':hist,'policy_file':policy}


def load_arrays(path):
    with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    required=('filenames','labels','pos_hist','neg_hist','detection_probability')
    native.require(all(k in arrays for k in required),'Missing histogram arrays')
    n=len(arrays['filenames']);p=arrays['pos_hist'];q=arrays['neg_hist'];lab=arrays['labels']
    native.require(n>0 and len(set(arrays['filenames'].tolist()))==n and p.shape==q.shape==(n,1000) and
      np.isin(lab,(0,1)).all() and np.isfinite(arrays['detection_probability']).all() and
      ((arrays['detection_probability']>=0)&(arrays['detection_probability']<=1)).all() and
      (p>=0).all() and (q>=0).all(),'Invalid saved histogram data')
    gt=p.astype(np.int64).sum(1);total=gt+q.astype(np.int64).sum(1)
    native.require((total>0).all() and (gt[lab==0]==0).all() and (gt[lab==1]>0).all(),'Invalid GT class/counts in histogram')
    return arrays


def align_arrays(arrays,names):
    mapping={str(n):i for i,n in enumerate(arrays['filenames'])}
    native.require(len(mapping)==len(arrays['filenames']) and all(str(n) in mapping for n in names),'Saved histogram identity mismatch')
    indices=[mapping[str(n)] for n in names]
    return {k:v[indices] for k,v in arrays.items() if len(v)==len(arrays['filenames'])}


def select_smoke(rows):
    chosen=[]
    for kind,count in (('Authentic',8),('Copy-Move',4),('Splicing',4)):
        pool=sorted((r for r in rows if r['tamper_type']==kind),key=lambda r:r['filename'])
        native.require(len(pool)>=count,'Insufficient smoke Validation rows')
        selected={native.identity(r):r for r in (max(pool,key=lambda r:r['native_grid_tiles']),min(pool,key=lambda r:r['original_width']*r['original_height']))}
        for row in pool:
            if len(selected)>=count:break
            selected[native.identity(row)]=row
        chosen.extend(list(selected.values())[:count])
    return sorted(chosen,key=lambda r:(r['class'],r['filename']))


def threshold_metrics(arrays,threshold):
    index=round(float(threshold)*1000)
    native.require(0<=index<1000 and abs(index/1000-float(threshold))<1e-9,'Threshold must be on the declared0.001grid')
    pos=arrays['pos_hist'].astype(np.int64);neg=arrays['neg_hist'].astype(np.int64);labels=arrays['labels']
    gt=pos.sum(1);valid=gt+neg.sum(1);tp=pos[:,index:].sum(1);fp=neg[:,index:].sum(1);pred=tp+fp;fn=gt-tp
    f1=2*tp/np.maximum(gt+pred,1);iou=tp/np.maximum(tp+fp+fn,1);tampered=labels==1;au=labels==0
    return {'macro_f1':float(f1[tampered].mean()),'macro_iou':float(iou[tampered].mean()),
      'micro_f1':float(2*tp[tampered].sum()/max(1,2*tp[tampered].sum()+fp[tampered].sum()+fn[tampered].sum())),
      'au_pixel_fp_rate':float(fp[au].sum()/valid[au].sum()),'Au_any_mask_images':int(sum(au&(pred>0))),
      'zero_overlap':int(sum(tampered&(tp==0))),'empty_prediction':int(sum(tampered&(pred==0))),
      'nonempty_zero_overlap':int(sum(tampered&(tp==0)&(pred>0))),
      'F1_ge0.9':int(sum(tampered&(f1>=.9))),'F1_ge0.8':int(sum(tampered&(f1>=.8))),
      'F1_ge0.5':int(sum(tampered&(f1>=.5))),'threshold':float(threshold)}


def summarise(arrays,exact_ap=None,exact_available=True):
    result=tools.validation_summary(arrays['pos_hist'],arrays['neg_hist'],arrays['labels'],arrays['detection_probability'],
                                    au_fp_cap=.01,exact_macro_ap=exact_ap)
    if not exact_available:result['macro_ap']=None
    result['macro_ap_exact_available']=bool(exact_available)
    lab=arrays['labels'].astype(bool);det=arrays['detection_probability']>=.5
    dtp=int((lab&det).sum());dfp=int((~lab&det).sum());dfn=int((lab&~det).sum());dtn=int((~lab&~det).sum())
    result['detection_threshold_fixed']=.5
    result['detection_F1_fixed0_5']=2*dtp/max(1,2*dtp+dfp+dfn)
    result['detection_balanced_accuracy_fixed0_5']=.5*(dtp/max(1,dtp+dfn)+dtn/max(1,dtn+dfp))
    result['detection_Au_false_positive_images_fixed0_5']=dfp
    result.update(threshold_metrics(arrays,result['threshold_constrained']))
    native.require(result['constraint_met'],'No threshold satisfies the declared native-GT Au pixel FP cap')
    return result


def compare_legacy(current,expected,source,smoke,tolerance=5e-4):
    expected=align_arrays(expected,current['filenames'])
    native.require(np.array_equal(current['labels'],expected['labels']) and
      np.array_equal(current['pos_hist'].sum(1),expected['pos_hist'].sum(1)) and
      np.array_equal((current['pos_hist']+current['neg_hist']).sum(1),(expected['pos_hist']+expected['neg_hist']).sum(1)),
      'Legacy512 GT/valid geometry differs from source report')
    differences={}
    for threshold in (.5,source['freeze_policy']['threshold']):
        a=threshold_metrics(current,threshold);b=threshold_metrics(expected,threshold)
        for key in ('macro_f1','au_pixel_fp_rate'):
            differences[f'{key}@{threshold}']=abs(a[key]-b[key])
    det_error=float(np.max(np.abs(current['detection_probability']-expected['detection_probability'])))
    native.require(max(differences.values())<=tolerance and det_error<=1e-3,
                   'Frozen512 inference did not reproduce saved source results; review model loading/inputs')
    return {'passed':True,'scope':'matching selected subset' if smoke else 'all1135Validation images',
            'metric_absolute_errors':differences,'max_detection_probability_error':det_error,
            'metric_tolerance':tolerance,'detection_probability_tolerance':1e-3}


class ValidationAudit(native.ReadAudit):
    def __init__(self,rows,*args):
        native.require(all(r['split']=='validation' for r in rows),'Only Validation may enter comparison byte allowlist')
        super().__init__(rows,*args);self.lock=threading.RLock();self.events=0
    def decode(self,path,flag,cv2):
        path=Path(path).resolve()
        with self.lock:
            if path not in self.allowed:self.blocked.append(str(path));raise RuntimeError('Blocked unlisted pixel byte read')
            split,representation,kind,expected=self.allowed[path]
            native.require(split=='validation','Non-Validation pixel read forbidden')
            self.counts[(split,representation,kind,'attempts')]+=1
        entry=dict(path=str(path),split=split,representation=representation,kind=kind,bytes_read=0,sha256='',decoded=False,error='')
        try:
            blob=path.read_bytes();digest=hashlib.sha256(blob).hexdigest();entry.update(bytes_read=len(blob),sha256=digest)
            native.require(expected is None or digest==expected,'Native source bytes changed')
            array=cv2.imdecode(np.frombuffer(blob,np.uint8),flag)
            native.require(array is not None and array.dtype==np.uint8,'Cannot decode uint8 comparison image/mask')
            entry['decoded']=True
            with self.lock:self.counts[(split,representation,kind,'successes')]+=1
            return array
        except BaseException as error:entry['error']=str(error);raise
        finally:
            with self.lock:
                self.writer.writerow(entry);self.events+=1
                if self.events%500==0:self.stream.flush()
    def summary(self):
        with self.lock:
            result=super().summary();result['only_validation_pixels_permitted']=True
            result['processed512_integrity']='Each decoded processed image/mask must exactly reconstruct from native bytes and pinned geometry'
            return result


class ComparisonDataset:
    def __init__(self,rows,audit,native_root,processed_root,reconstruction,cv2):
        self.rows=rows;self.audit=audit;self.native_root=native_root;self.processed_root=processed_root
        self.reconstruction=reconstruction;self.cv2=cv2
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];native.require(row['split']=='validation','Non-Validation comparison row')
        cv=self.cv2;h,w=row['original_height'],row['original_width']
        rgb=self.audit.decode(native.safe_path(self.native_root,row['image_path']),cv.IMREAD_COLOR,cv)
        native.require(rgb.shape==(h,w,3),'Native image dimensions changed')
        gt=np.zeros((h,w),np.uint8)
        if row['mask_path']:
            gt=self.audit.decode(native.safe_path(self.native_root,row['mask_path']),cv.IMREAD_UNCHANGED,cv)
            native.require(gt.shape==(h,w) and np.isin(gt,(0,255)).all() and gt.any(),'Invalid original GT')
        q=row['_processed'];processed=self.audit.decode(native.safe_path(self.processed_root,q['image_path']),cv.IMREAD_COLOR,cv)
        native.require(np.array_equal(processed,self.reconstruction(rgb,row['_geometry'],False,cv)),
                       'Processed512 image no longer reconstructs exactly from original')
        target512=np.zeros((512,512),np.uint8)
        if q['mask_path']:
            target512=self.audit.decode(native.safe_path(self.processed_root,q['mask_path']),cv.IMREAD_UNCHANGED,cv)
            native.require(np.array_equal(target512,self.reconstruction(gt,row['_geometry'],True,cv)),
                           'Processed512 GT differs from original GT reconstruction')
        g=row['_geometry'];rw,rh=int(g['resized_width']),int(g['resized_height']);top,left=int(g['pad_top']),int(g['pad_left'])
        valid=np.zeros((512,512),np.uint8);valid[top:top+rh,left:left+rw]=1
        native.require(int(valid.sum())==rw*rh and not target512[valid==0].any(),'Invalid frozen valid geometry')
        return row,np.ascontiguousarray(processed[:,:,::-1]),target512,valid,gt


def source_digest(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        t=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()


def aggregate_rows(rows):
    result=[]
    for rep in ('resized512','native'):
        for model in ('rgb','rgb_srm'):
            group=[r for r in rows if r['representation']==rep and r['model']==model]
            native.require(len(group)==3,'Incomplete three-seed comparison group')
            out={'representation':rep,'model':model,'training_seeds':'2026,2027,2028'}
            for key in ('macro_f1','macro_f1_fixed','macro_ap','detection_auc','au_pixel_fp_rate','zero_overlap'):
                values=[r[key] for r in group]
                out[key+'_mean']=None if any(v is None for v in values) else statistics.mean(values)
                out[key+'_sample_SD']=None if any(v is None for v in values) else statistics.stdev(values)
            result.append(out)
    return result
