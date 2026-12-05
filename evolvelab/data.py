"""Public data ingestion, validation and disjoint reproducible partitions."""
import base64
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from .domain import AA, WT_KEY, sequence, mutations, mutation_count

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/four_mutations_full_data.csv.zip"
PROCESSED = ROOT / "data/processed/gb1.csv"
MANIFEST = ROOT / "data/manifest.json"
BLOB = "ab203c77b591cec9cac8263afcc1ea172c979d8b"
SOURCE = f"https://api.github.com/repos/J-SNACKKB/FLIP/git/blobs/{BLOB}"

def download():
    RAW.parent.mkdir(parents=True,exist_ok=True)
    if RAW.exists() and zipfile.is_zipfile(RAW):
        return
    request = urllib.request.Request(SOURCE,headers={"Accept":"application/vnd.github.raw+json", "User-Agent":"EvolveLab/0.1"})
    with urllib.request.urlopen(request,timeout=60) as response:
        payload = response.read()
    if not payload.startswith(b"PK"):
        payload = base64.b64decode(json.loads(payload)["content"])
    if hashlib.sha1(f"blob {len(payload)}\0".encode()+payload).hexdigest() != BLOB:
        raise ValueError("Source Git blob hash mismatch; refusing unverified data.")
    RAW.write_bytes(payload)

def prepare(seed=42, train_n=768, val_n=384, test_n=2048, pool_n=8000):
    download()
    payload = RAW.read_bytes()
    if hashlib.sha1(f"blob {len(payload)}\0".encode()+payload).hexdigest() != BLOB:
        raise ValueError("Cached source Git blob hash mismatch.")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.endswith('.csv') and not n.startswith('__MACOSX')]
        if len(names) != 1:
            raise ValueError(f"Ambiguous data archive: {names}")
        raw = pd.read_csv(archive.open(names[0]),low_memory=False)
    # Source uses 'Variants' and the misspelled 'Fitness'/'Fittness'; fail explicitly on drift.
    cols = {c.lower().strip(): c for c in raw.columns}
    key_col = next((cols[c] for c in ('variants','variant','mutant','mutations') if c in cols),None)
    fit_col = next((cols[c] for c in ('fitness','fittness','target') if c in cols),None)
    if key_col is None or fit_col is None:
        raise ValueError(f"Unsupported source columns: {list(raw.columns)}")
    frame = pd.DataFrame({'key':raw[key_col].astype(str).str.strip(), 'fitness':pd.to_numeric(raw[fit_col],errors='coerce')})
    valid = frame.key.map(lambda k: len(k)==4 and all(a in AA for a in k)) & np.isfinite(frame.fitness) & (frame.fitness >= 0)
    frame = frame.loc[valid].copy()
    duplicates = int(frame.key.duplicated().sum())
    frame = frame.groupby('key',as_index=False).fitness.mean().sort_values('key').reset_index(drop=True)
    frame['sequence'] = frame.key.map(sequence)
    frame['mutations'] = frame.key.map(lambda k: ':'.join(mutations(k)) or 'WT')
    frame['n_mutations'] = frame.key.map(mutation_count)
    frame['split'] = 'unused'
    # WT is known at round zero. No target-based stratification or filtering.
    if WT_KEY not in set(frame.key):
        raise ValueError('WT missing from assay; do not invent a WT score.')
    wt_index = frame.index[frame.key == WT_KEY][0]
    indices = np.random.default_rng(seed).permutation(frame.index[frame.key != WT_KEY])
    sizes = {'train':train_n-1,'validation':val_n,'test':test_n,'pool':pool_n}
    if sum(sizes.values()) > len(indices):
        raise ValueError('Requested partitions exceed measured data.')
    offset = 0
    for name,n in sizes.items():
        frame.loc[indices[offset:offset+n],'split'] = name
        offset += n
    frame.loc[wt_index,'split'] = 'train'
    PROCESSED.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(PROCESSED,index=False)
    meta = {'dataset':'GB1 four-site binding assay', 'reference':'Wu et al., eLife 2016;5:e16965',
        'source_url':SOURCE,'source_git_blob':BLOB,'source_sha256':hashlib.sha256(payload).hexdigest(),
        'source_rows':len(raw),'valid_unique_rows':len(frame),'invalid_rows_removed':int((~valid).sum()),
        'duplicate_rows_aggregated':duplicates,'split_seed':seed,'split_counts':frame.split.value_counts().to_dict(),
        'wt_key':WT_KEY,'wt_sequence':sequence(WT_KEY),'wt_fitness':float(frame.loc[wt_index,'fitness']),
        'target':'Published nonnegative binding fitness; higher is better. Fit on log1p(fitness).',
        'sequence_note':'First 56 residues (MQY...VTE) of source WT sequence; longer FLIP/PDB fusion tail omitted consistently. Key and numbering follow V39/D40/G41/V54.',
        'source_keep_note':'Use all finite nonnegative source fitness values, including keep=False; do not use FLIP prefiltered keep flag or official splits. Zero fitness is retained. Low-count measurement noise remains a limitation.',
        'license':'Original assay CC BY 4.0; FLIP modifications AFL-3.0. See THIRD_PARTY.md.',
        'split_note':'Custom random split; not official FLIP extrapolation splits. Test never used as round oracle.'}
    MANIFEST.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    return meta

def load_partitions():
    if not PROCESSED.exists():
        raise FileNotFoundError('Run python -m evolvelab.cli prepare first.')
    frame = pd.read_csv(PROCESSED,keep_default_na=False)
    return {s: frame.loc[frame.split==s,['key','sequence','mutations','n_mutations','fitness']].reset_index(drop=True)
            for s in ('train','validation','test','pool')}

class VirtualOracle:
    """Only reveal selected IDs. Agent receives the label-free catalogue separately."""
    def __init__(self, frame):
        self._frame = frame.set_index('key',drop=False)
        self.revealed = set()

    def measure(self, keys):
        if len(keys) != len(set(keys)) or set(keys) & self.revealed:
            raise ValueError('Repeated measurements are not allowed.')
        if not set(keys) <= set(self._frame.index):
            raise ValueError('Unmeasured candidate outside retrospective assay pool.')
        self.revealed.update(keys)
        return self._frame.loc[keys].reset_index(drop=True).copy()
