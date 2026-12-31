import os,sys,ctypes,json,subprocess,tempfile,hashlib
from pathlib import Path
root=Path.cwd()
manifest=json.loads(Path('manifest.json').read_text())
assert Path('VERSION').read_text().strip()==manifest['version']=='2.7.3-neith.4'
for name,h in manifest['libraries'].items():
 p=root/name
 assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==h
 if not name.startswith('sm'):continue
 so=ctypes.CDLL(str(p))
 for sym in (['dsv4_create','dsv4_destroy','dsv4_eos'] if 'qdsv4' in name else ['qe_create','qe_destroy','qe_max_context']):getattr(so,sym)
 assert 'sm_'+p.parent.name[2:] in subprocess.check_output(['cuobjdump','--list-elf',str(p)],text=True)
 print('OK',name)
for model,lib,archs in [('qwen3_5','qengine',[75,80,86]),('qwen4_exp','qflash',[75,80,86]),('qwen4_moe','qflash_q35',[75,80,86]),('muse_glimmer','qglimmer',[75,86]),('glm5_next','qglm',[86]),('inkling2','qinkling',[86]),('gpt_oss','qgptoss',[86]),('m5','qmistral5',[86]),('bad','none',[])]:
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)
  (p/'config.json').write_text(json.dumps({'model_type':model}))
  if model=='m5':
   (p/'tekken.json').write_text('{}')
   (p/'params.json').write_text('{"gdp":{}}')
  for sm in [75,80,86]:
   r=subprocess.run(['sh','launch.sh','--model',d,'--check-engine'],capture_output=True,env=dict(os.environ,QE_SM=str(sm),PYTHON=sys.executable),text=True)
   assert (r.returncode==0 and f'/sm{sm}/lib{lib}.so' in r.stderr) if sm in archs else r.returncode==2,(r,sm,model)
print('27 checks OK')

from unittest.mock import patch
import universal
for arch, cards, engine, override, expected in [
    ('75',2,'qglimmer',None,'1,gain=4'),
    ('75',2,'qglimmer','1,gain=8','1,gain=8'),
    ('75',1,'qglimmer',None,None),
    ('86',2,'qglimmer',None,None),
    ('75',2,'qflash_q35',None,None),
]:
    with patch.dict(os.environ, {'QE_ENGINE':engine, 'QE_SM':'auto'}), patch.object(universal,'device_sm',return_value=(arch,cards)):
        os.environ.pop('GLIMMER_TOGETHER',None)
        if override:
            os.environ['GLIMMER_TOGETHER']=override
        universal.main(['--check-engine'])
        assert os.getenv('GLIMMER_TOGETHER')==expected
