"""Create a source + results hand-in archive without secrets, caches or environment."""
from pathlib import Path
import zipfile

root=Path(__file__).resolve().parents[1]
destination=root/'deliverables/EvolveLab_GB1_delivery.zip'
destination.parent.mkdir(exist_ok=True)
files=[]
for folder in ('evolvelab','frontend','knowledge','tests','docs','scripts','outputs','deploy'):
    for path in (root/folder).rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ('.pyc','.joblib'):
            files.append(path)
for name in ('README.md','LICENSE','THIRD_PARTY.md','requirements.txt','requirements-lock.txt','requirements-server.txt','.gitignore','.dockerignore','.env.example','start.ps1','data/manifest.json','Dockerfile','compose.yaml'):
    files.append(root/name)
with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as archive:
    for path in sorted(files):
        archive.write(path,Path('EvolveLab_GB1')/path.relative_to(root))
with zipfile.ZipFile(destination) as archive:
    assert archive.testzip() is None
    assert not any('/.env' in n and not n.endswith('.env.example') for n in archive.namelist())
print(f'{destination}\n{len(files)} files, {destination.stat().st_size:,} bytes')
