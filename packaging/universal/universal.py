"""Resolve a QEngine model library using CUDA's visible device ordinals."""
import argparse
import ctypes as C
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'server'))
from model_profile import Profile, FAMILIES, Q35_DEFAULTS

def device_sm(selected):
    driver = C.CDLL("libcuda.so.1")
    def check(code):
        if code:
            raise SystemExit(f"CUDA driver error {code}. Check the driver and CUDA_VISIBLE_DEVICES.")
    check(driver.cuInit(0))
    count = C.c_int()
    check(driver.cuDeviceGetCount(C.byref(count)))
    ids = list(range(count.value)) if not selected else [int(x) for x in selected.split(",")]
    if not ids or len(ids) != len(set(ids)) or any(i < 0 or i >= count.value for i in ids):
        raise SystemExit("Check selected GPU indices and CUDA_VISIBLE_DEVICES.")
    arch = set()
    for i in ids:
        dev, major, minor = C.c_int(), C.c_int(), C.c_int()
        check(driver.cuDeviceGet(C.byref(dev), i))
        check(driver.cuDeviceGetAttribute(C.byref(major), 75, dev))
        check(driver.cuDeviceGetAttribute(C.byref(minor), 76, dev))
        arch.add(str(major.value * 10 + minor.value))
    if len(arch) != 1:
        raise SystemExit("Select GPUs of the same architecture with CUDA_VISIBLE_DEVICES.")
    return arch.pop(), len(ids)

def main(argv):
    env = os.environ
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument('--model')
    ap.add_argument('--cards','--devices')
    ap.add_argument('--engine-lib')
    ap.add_argument('--check-engine', action='store_true')
    a, _ = ap.parse_known_args(argv)
    if a.engine_lib:
        ap.error("Use QE_ENGINE for library selection.")
    if not a.model and ('--help' in argv or '-h' in argv):
        os.execv(sys.executable,[sys.executable,'server/app.py','--help'])
    engine = env.get("QE_ENGINE","auto")
    if a.model:
        if not Path(a.model).exists():
            ap.error(f"Model path not found: {a.model}")
        p = Profile(a.model)
        if p.family=='qwen38-27b' and p.model_type not in ('qwen3_5','qwen3_5_text','qwen3_8','qwen3_8_text'):
            ap.error(f"Unsupported model_type {p.model_type!r}")
        actual = Path(p.defaults['lib']).stem.removeprefix('lib')
        if engine not in ('auto',actual):
            ap.error(f"QE_ENGINE={engine} conflicts with model library {actual}")
        engine = actual
    if engine not in {Path(p['lib']).stem[3:] for p in [*FAMILIES.values(),Q35_DEFAULTS]}:
        ap.error('Pass --model /absolute/path/to/weights')
    sm = env.get('QE_SM','auto')
    count = None
    if sm=='auto' or not a.check_engine:
        detected,count = device_sm(a.cards)
        if sm not in ('auto',detected):
            ap.error(f'QE_SM={sm} conflicts with detected SM{detected}')
        sm = detected
    lib = ROOT/f'sm{sm}'/f'lib{engine}.so'
    if sm not in ('75','80','86') or not lib.is_file():
        ap.error(f'{engine} is unavailable on SM{sm} in this build')
    opts=['--vision','0']
    if sm=='75' and engine=='qflash_q35':
        for k,v in dict(FLASH_MAX_SEQS=1,FLASH_PAR='tp',FLASH_PP_CP=0,FLASH_NGRAM_PIN=1,
                        FLASH_PF_SP_MIN=2147483647,FLASH_ROUTE=4,FLASH_KV_ARCHIVE_GB=24,
                        FLASH_PREFIX_GB=8,FLASH_CARD_CAL=0,FLASH_WEIGHTS_COLD=0,
                        QE_DECODE_COMM='host',CUDA_MODULE_LOADING='EAGER').items():
            env.setdefault(k,str(v))
        opts += ['--max-ctx','262144','--mtp-k','2','--prefill-chunk','512']
    if sm=='75' and engine=='qglimmer':
        if count == 2:
            # Dual SM75 Glimmer only. All tuning switches remain overridable.
            for k, v in dict(NEITH_GEMM=2, NEITH_DSTEP=1, NEITH_VERIFY_LIMIT=15,
                             NEITH_DRAFT_WARM=96, NEITH_CAL_SCALE=80,
                             NEITH_CAL_COST=85, NEITH_FREQ=1).items():
                env.setdefault(k, str(v))
            mode = env.setdefault("GLIMMER_TOGETHER", "1,gain=4")
            print(f"[universal] GLIMMER_TOGETHER={mode}", file=sys.stderr, flush=True)
        if count and count>2:
            ap.error('Select one or two CMP50 GPUs with CUDA_VISIBLE_DEVICES')
        env.update(QE_MAX_SEQS='1',GLIMMER_SLOTS='1',GLIMMER_KV='8',QE_FETCH_ASSETS='0')
        opts += ['--max-ctx','8192','--think','0','--served-name','muse']
        if not a.cards and count:
            opts += ['--cards',','.join(map(str,range(count)))]
        if not any(x.split('=')[0] in ('--drafts','--assistant') for x in argv):
            opts += ['--drafts',env.get('MUSE_DRAFT','off')]
    print(f'[universal] SM{sm} {lib}',file=sys.stderr,flush=True)
    if not a.check_engine:
        os.execv(sys.executable,[sys.executable,'server/app.py','--engine-lib',str(lib),*opts,*argv])

if __name__=='__main__':
    try:
        main(sys.argv[1:])
    except (ValueError,OSError) as exc:
        sys.exit(str(exc))
