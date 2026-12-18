"""03_TRAIN - IMD2020 native training, same recipe as the final CASIA six-model ensemble.
Run in Python IDLE with F5. One model per run (6 runs in total):

    MODEL = 'r18'  SEED = 2026 / 2027 / 2028      (ResNet18 + SRM, CASIA stage47/48)
    MODEL = 'r34'  SEED = 2026 / 2027 / 2028      (ResNet34 + SRM, CASIA stage55)

Order for each MODEL:  MODE = 'SMOKE' once (2 tiny epochs, ~5-10 min)  ->  MODE = 'FULL' per seed.
If a FULL run is interrupted: same settings + RESUME = True.

Initialization = the SAME untrained-on-CASIA weights CASIA started from (initial38: ImageNet ResNet18
encoder + decoder/heads/SRM branch initialised with seed 2026). ResNet34: ImageNet ResNet34 encoder +
the same non-encoder tensors. Nothing learned on CASIA is used.

Folder layout:
    <parent>\\01_SPLIT\\reports\\...            (frozen split, read only)
    <parent>\\03_TRAIN\\TRAIN_IMD.py, imd_engine.py, casia_recipe\\...
    <parent>\\03_TRAIN\\reports\\<run>\\          (logs, history, summary - small files)
    <parent>\\03_TRAIN\\checkpoints\\<run>\\      (last.pt / best_checkpoint.pt - large)
"""
from datetime import datetime
from pathlib import Path
import importlib.util
import json
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

# ============================== SETTINGS (edit only these)
MODEL = 'r34'          # 'r18' or 'r34'
SEED = 2028            # 2026, 2027, 2028
MODE = 'FULL'        # 'SMOKE' first, then 'FULL'
RESUME = False         # True only to continue an interrupted FULL run
MICRO_BATCH = 4        # if CUDA runs out of memory set 2 (effective batch stays 8)
CKPT_ROOT = Path(__file__).resolve().parent / 'checkpoints'   # inside 03_TRAIN (D: is for data only)
INITIAL38 = Path(r'C:\Users\ASUS\OneDrive\Documents\فاينل\original\04_Approved_Networks_Original_20261025_171356_341199'
                 r'\Provenance\Initial_Weights\initial_srm_state.pt')
# ==============================

INIT38_SHA256 = 'd8fa7d8f64bcc7f0b0269575bff5356e1217ca8665ef962133f6d3d490139daa'   # from CASIA stage46/47
R18_PARAMETERS = 12536859
SPLIT_DIR = next((p for p in (HERE.parent / '01_SPLIT' / 'reports', HERE.parent / '01_SPLIT' / '01_SPLIT' / 'reports')
                  if (p / 'split_summary.json').is_file()), HERE.parent / '01_SPLIT' / 'reports')
RECIPE_DIR = HERE / 'casia_recipe'
FULL = dict(epochs=40, min_epochs=12, patience=8, threads=4, prefetch=4)
SMOKE = dict(epochs=2, min_epochs=1, patience=1, threads=2, prefetch=4)

import imd_engine as E


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def verify_recipe():
    expected = json.loads((RECIPE_DIR / 'CASIA_SHA256.json').read_text(encoding='utf-8'))
    for rel, digest in expected.items():
        E.require(E.sha256(RECIPE_DIR / rel) == digest, 'CASIA recipe file changed: ' + rel)
    return expected


def load_casia_modules():
    sys.path.insert(0, str(RECIPE_DIR))
    sys.path.insert(0, str(RECIPE_DIR / '13_ResNet18_Baseline_512'))
    module_at('masked_pooling_baseline_512', RECIPE_DIR / '13_ResNet18_Baseline_512' / 'masked_pooling_baseline_512.py')
    module_at('resnet18_baseline_512', RECIPE_DIR / '13_ResNet18_Baseline_512' / 'resnet18_baseline_512.py')
    module_at('srm_math38', RECIPE_DIR / '39_ResNet18_RGB_SRM_Recipe_512' / 'srm_math38.py')
    srm = module_at('resnet18_srm38', RECIPE_DIR / '39_ResNet18_RGB_SRM_Recipe_512' / 'resnet18_srm38.py')
    recipe = module_at('recipe46', RECIPE_DIR / 'recipe46.py')
    tools = module_at('f1_tools_512', RECIPE_DIR / 'f1_tools_512.py')
    return srm, recipe, tools


def initial_state(torch, torchvision, nn, srm, log):
    E.require(INITIAL38.is_file(), 'INITIAL38 not found: ' + str(INITIAL38))
    E.require(E.sha256(INITIAL38) == INIT38_SHA256, 'INITIAL38 is not the CASIA initial38 file (SHA256 differs)')
    payload = torch.load(INITIAL38, map_location='cpu', weights_only=True)
    E.require(payload.get('purpose') == 'PRE_FINAL38_RGB_SRM_UNTRAINED_CASIA_INITIALIZATION' and payload.get('seed') == 2026,
              'Unexpected initial38 payload')
    state38 = payload['model_state_dict']
    # proof that the encoder is plain ImageNet ResNet18 (nothing learned on CASIA)
    reference = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).state_dict()
    names = {'stem.0': 'conv1', 'stem.1': 'bn1'}
    diff = 0.0
    for key, value in state38.items():
        if not key.startswith('encoder.'):
            continue
        tail = key[len('encoder.'):]
        for a, b in names.items():
            if tail.startswith(a + '.'):
                tail = b + tail[len(a):]
        if value.dtype.is_floating_point:
            diff = max(diff, float((value - reference[tail]).abs().max()))
    E.require(diff == 0.0, f'initial38 encoder is not exactly ImageNet ResNet18 (max diff {diff})')
    log('Initial weights: CASIA initial38 (untrained on CASIA); encoder == ImageNet ResNet18 exactly')

    if MODEL == 'r18':
        cls = srm.ResNet18SRM38
        def make(pretrained=False):
            return cls(branch_seed=2026)
        return make, state38, R18_PARAMETERS

    base = srm.ResNet18SRM38

    class ResNet34SRM55(base):
        """Stage55: the RGB+SRM model with the ResNet18 encoder replaced by ResNet34 (same channel widths)."""
        def __init__(self, pretrained_encoder):
            super().__init__(branch_seed=2026)
            weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained_encoder else None
            backbone = torchvision.models.resnet34(weights=weights)
            self.encoder = nn.ModuleDict({'stem': nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu),
                                          'pool': backbone.maxpool, 'layer1': backbone.layer1, 'layer2': backbone.layer2,
                                          'layer3': backbone.layer3, 'layer4': backbone.layer4})
            self.train(True)

    torch.manual_seed(2026)
    model = ResNet34SRM55(pretrained_encoder=True)
    target = model.state_dict()
    for key, value in state38.items():
        if key.startswith('encoder.'):
            continue
        E.require(key in target and target[key].shape == value.shape, 'Non-encoder tensor mismatch: ' + key)
        target[key] = value.clone()
    E.require(not [k for k in target if not k.startswith('encoder.') and k not in state38], 'Unexpected ResNet34 tensors')
    model.load_state_dict(target, strict=True)
    state34 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    count = sum(p.numel() for p in model.parameters())
    log('ResNet34: ImageNet ResNet34 encoder + initial38 decoder/heads/SRM branch')

    def make(pretrained=False):
        return ResNet34SRM55(pretrained_encoder=False)
    return make, state34, count


def smoke_passed(model):
    for f in sorted((HERE / 'reports').glob(f'{model}_seed*_SMOKE_*/summary.json'), reverse=True):
        if json.loads(f.read_text(encoding='utf-8')).get('status') == 'IMD_SMOKE_PASSED':
            return str(f.parent)
    return None


def main():
    E.require(MODEL in ('r18', 'r34') and SEED in (2026, 2027, 2028) and MODE in ('SMOKE', 'FULL'), 'Check SETTINGS')
    smoke = MODE == 'SMOKE'
    E.require(not (smoke and RESUME), 'RESUME is only for FULL runs')
    run_name = f'{MODEL}_seed{SEED}_{MODE}' + (datetime.now().strftime('_%Y%m%d_%H%M%S') if smoke else '')
    report_dir = HERE / 'reports' / run_name
    ckpt_dir = CKPT_ROOT / run_name
    if not smoke and not RESUME:
        E.require(not (report_dir / 'config.json').exists(),
                  f'{run_name} already exists. Use RESUME = True, or rename the old folders yourself.')
    report_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = E.Logger(report_dir / 'run_log.txt')
    log('=' * 70)
    log('03_TRAIN IMD2020 |', run_name, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    log('Reports    :', report_dir)
    log('Checkpoints:', ckpt_dir)
    log('Split      :', SPLIT_DIR)
    started = time.perf_counter()
    try:
        recipe_hashes = verify_recipe()
        log('CASIA recipe files verified (SHA256 identical to the CASIA training copies)')
        prerequisite = None
        if not smoke:
            prerequisite = smoke_passed(MODEL)
            E.require(prerequisite is not None, f'Run MODE = "SMOKE" for MODEL = "{MODEL}" first (it must pass).')
        data_root, rows, split_summary = E.load_split(SPLIT_DIR)
        log(f'Split verified: Train {len(rows["train"])} | Validation {len(rows["val"])} | Test not loaded')
        guard = E.ReadGuard(data_root, rows)
        train_rows, val_rows = rows['train'], rows['val']
        if smoke:
            train_rows = E.smoke_subset(train_rows, 16, 16); val_rows = E.smoke_subset(val_rows, 8, 8)

        import torch, torchvision
        from torch import nn
        srm, recipe, tools = load_casia_modules()
        make, state, count = initial_state(torch, torchvision, nn, srm, log)

        def build_model(device):
            torch.manual_seed(SEED)
            model = make(); model.load_state_dict(state, strict=True)
            E.require(sum(p.numel() for p in model.parameters()) == count, 'Parameter count changed')
            return model.to(device)

        settings = SMOKE if smoke else FULL
        cfg = {'run_name': run_name, 'dataset': 'IMD2020', 'model': MODEL, 'encoder':
               'ResNet18 ImageNet (initial38)' if MODEL == 'r18' else 'ResNet34 ImageNet + initial38 non-encoder',
               'parameters': count, 'seed': SEED, 'initialization_seed': 2026, 'smoke': smoke,
               'epochs': settings['epochs'], 'min_epochs': settings['min_epochs'], 'patience': settings['patience'],
               'threads': settings['threads'], 'prefetch': settings['prefetch'],
               'micro_batch': MICRO_BATCH, 'effective_batch': 8, 'AMP': 'fp16', 'EMA_decay': .999,
               'encoder_lr': recipe.LR_ENCODER, 'rest_lr': recipe.LR_REST, 'weight_decay': recipe.WEIGHT_DECAY,
               'loss': f'pos_weight {recipe.POS_WEIGHT} BCE + Tversky a{recipe.TVERSKY_ALPHA} b{recipe.TVERSKY_BETA} '
                       f'+ {recipe.W_DETECTION} detection BCE',
               'schedule': 'warmup 1 epoch then cosine, floor 0.01', 'grad_clip': 1.0,
               'training_views': 'one uniform native 512 crop per image per epoch + dihedral augmentation',
               'validation': 'native tiles 512 stride 384, mean logits, sigmoid; detection = max tile logit',
               'selection': 'best Validation macro F1 under Au pixel FP cap 0.01 (EMA weights)',
               'mask_rule': 'P->L, max over RGB channels, >127', 'train_images': len(train_rows),
               'validation_images': len(val_rows), 'split_sha256': {k: v['sha256'] for k, v in split_summary['splits'].items()},
               'casia_recipe_sha256': recipe_hashes, 'initial38_sha256': INIT38_SHA256,
               'engine_sha256': E.sha256(HERE / 'imd_engine.py'), 'smoke_reference': prerequisite,
               'torch': str(torch.__version__), 'Test': 'never loaded'}
        log(f'Model {MODEL} | parameters {count:,} | seed {SEED} | epochs {cfg["epochs"]}')
        summary = E.run(report_dir, ckpt_dir, cfg, build_model, train_rows, val_rows, guard,
                        torch, recipe, tools, log, RESUME)
        v = summary['validation']
        log('-' * 70)
        log(f"STATUS = {summary['status']} | best epoch {summary['best_epoch']} | stop: {summary['stop_reason']}")
        log(f"Validation macro F1 {v['macro_f1_constrained']:.4f} (thr {v['threshold_constrained']:.3f}, "
            f"Au FP {v['au_pixel_fp_rate_constrained']:.4f}) | AP {v['macro_ap']:.4f} | AUC {v['detection_auc']:.4f}")
        log(f"Peak GPU memory {summary['peak_cuda_allocated_mib']:.0f} MiB | total {(time.perf_counter() - started) / 3600:.2f} h")
        log('Test: not evaluated. Send summary.json and run_log.txt.')
    except BaseException as error:
        E.atomic_json(report_dir / 'failure.json', {'status': 'IMD_FAILED', 'error': str(error),
                                                    'traceback': traceback.format_exc()})
        log('STATUS = IMD_FAILED |', error)
        log('See failure.json in', report_dir)
        raise


if __name__ == '__main__':
    main()
