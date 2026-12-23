from pathlib import Path
import base64, zipfile, io, json
root=Path.cwd()
archive=io.BytesIO()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for folder in ['model','dataloader','options','util']:
        for p in (root/folder).glob('*.py'):
            z.write(p,p.relative_to(root).as_posix())
    for p in ['audit_data.py','evaluate.py','train_coarse.py','train_fine.py']:
        z.write(root/p,p)
encoded=base64.b64encode(archive.getvalue()).decode()
setup='''import subprocess, sys, os, zipfile, base64, io
from pathlib import Path
import torch
print(torch.__version__, torch.cuda.is_available(), flush=True)
assert torch.cuda.is_available(), 'GPU required'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown', 'dominate', 'einops', 'lpips'], check=True)
root = Path('/kaggle/working/PGRIN')
root.mkdir(exist_ok=True)
'''+f"zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))).extractall(root)\n"+'''os.chdir(root)
'''
data='''import gdown
source = Path('/kaggle/temp/pgrin-data')
source.mkdir(parents=True, exist_ok=True)
for label, file_id in [('images','11dbMGTBCt5EApq3oC0knv2FwMbSIhy1e'),('mask_eyeglasses','1ARFXfw6712vSx6x335bbXKgTdzh3rqHM')]:
    archive = source / (label + '.zip')
    dest = source / label
    if not dest.exists():
        result = gdown.download(id=file_id, output=str(archive), quiet=False)
        assert result, f'Download failed: {label}'
        dest.mkdir()
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        archive.unlink()
def find_image_dir(folder):
    dirs = [folder] + [p for p in folder.rglob('*') if p.is_dir()]
    return max(dirs, key=lambda p: sum(f.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'} for f in p.iterdir() if f.is_file()))
images = find_image_dir(source/'images')
masks = find_image_dir(source/'mask_eyeglasses')
print(images, masks, flush=True)
report = Path('/kaggle/working/audit')
subprocess.run([sys.executable,'audit_data.py',str(images),str(masks),str(report)],check=True)
'''
train='''output = Path('/kaggle/working/experiments')
common = ['--img_file',str(images),'--mask_file',str(masks),'--checkpoints_dir',str(output/'coarse'),'--checkpoints_dir_fine',str(output/'fine'),'--name','baseline','--name_fine','refine','--display_id','0','--nThreads','2','--gpu_ids','0','--seed','42']
train = common + ['--trainData',str(report/'train_names.npy'),'--batchSize','1','--max_steps','20','--print_freq','5','--no_html','--lambda_hole','1']
subprocess.run([sys.executable,'-u','train_coarse.py',*train],check=True)
subprocess.run([sys.executable,'-u','train_fine.py',*train,'--lr','0.00005','--fine_mean'],check=True)
'''
eval='''evaluate = common + ['--trainData',str(report/'val_names.npy'),'--phase','fine','--fine_mean','--how_many','10','--nsampling','2','--results_dir',str(output/'evaluation')]
subprocess.run([sys.executable,'-u','evaluate.py',*evaluate],check=True)
import pandas as pd
metrics = pd.read_csv(output/'evaluation/metrics.csv')
print(metrics.groupby('stage')[['psnr','hole_psnr','hole_mae','ssim','lpips']].mean())
print(pd.read_csv(output/'evaluation/diversity.csv').groupby('stage').pairwise_lpips.mean())
print(metrics.groupby(['stage','image']).hole_psnr.max().groupby('stage').mean())
'''
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[]}
for i,(typ,src) in enumerate([('markdown','# PGRIN: data audit and two-stage GPU smoke test\nOfficial PGRINet data. Twenty optimization steps per stage verify the pipeline; these results are experimental smoke-test results.'),('code',setup),('code',data),('code',train),('code',eval)]):
    cell={'cell_type':typ,'metadata':{},'source':src.splitlines(keepends=True),'id':f'pgrin-{i}'}
    if typ=='code': cell.update(execution_count=None,outputs=[]);compile(src,f'cell-{i}','exec')
    nb['cells'].append(cell)
folder=root/'kaggle_run';folder.mkdir(exist_ok=True)
(folder/'pgrin.ipynb').write_text(json.dumps(nb,indent=1))
(folder/'kernel-metadata.json').write_text(json.dumps({'id':'justkha05/pgrin-data-audit-smoke','title':'PGRIN data audit smoke','code_file':'pgrin.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,'enable_internet':True,'dataset_sources':[],'competition_sources':[],'kernel_sources':[]},indent=2))
