"""Bağımsız çalışma dizininde yayınlanmış protokolün tekrarı."""
from pathlib import Path
import shutil,sys,subprocess,tempfile
ROOT=Path(__file__).resolve().parent

def main():
    dest=Path(tempfile.mkdtemp(prefix='HotelScope_run_',dir=ROOT.parent))
    print('Çıktı dizini',dest,flush=True)
    for p in ROOT.glob('*.py'):shutil.copy2(p,dest/p.name)
    for p in ROOT.glob('*.ipynb'):shutil.copy2(p,dest/p.name)
    for name in ['requirements.txt','README.md']:shutil.copy2(ROOT/name,dest/name)
    shutil.copytree(ROOT/'data',dest/'data')
    (dest/'results').mkdir()
    shutil.copy2(ROOT/'results'/'split.csv',dest/'results'/'split.csv')
    for script,args in [('experiment.py',['models']),('explore.py',[]),('evaluate.py',['models']),('summarize.py',[])]:
        subprocess.run([sys.executable,'-X','utf8','-u',script,*args],cwd=dest,check=True)
    print('Yeniden üretim tamamlandı',dest)
if __name__=='__main__':main()
