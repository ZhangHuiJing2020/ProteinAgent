"""Fixed GB1 B1-domain task; 1-based positions follow Wu et al. (2016)."""
from itertools import product
import re

AA = "ACDEFGHIKLMNPQRSTVWY"
POSITIONS = (39, 40, 41, 54)
WT = "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
WT_KEY = "VDGV"
# Kyte-Doolittle hydropathy, approximate charge at neutral pH, side-chain volume.
HYDRO = dict(zip(AA, [1.8,2.5,-3.5,-3.5,2.8,-.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-.8,-.7,4.2,-.9,-1.3]))
VOLUME = dict(zip(AA, [88.6,108.5,111.1,138.4,189.9,60.1,153.2,166.7,168.6,166.7,162.9,114.1,112.7,143.8,173.4,89.,116.1,140.,227.8,193.6]))
GROUPS = {a: group for group, members in {
    "疏水": "AVILM", "芳香": "FWY", "极性": "STNQ", "正电": "KRH", "负电": "DE", "特殊": "CGP"
}.items() for a in members}

def validate_key(key):
    if not isinstance(key, str) or len(key) != 4 or any(a not in AA for a in key):
        raise ValueError("GB1 候选必须为四个标准氨基酸，例如 VDGV。")
    return key

def sequence(key):
    validate_key(key)
    chars = list(WT)
    for p, a in zip(POSITIONS, key):
        chars[p-1] = a
    return "".join(chars)

def key_from_sequence(seq):
    if not isinstance(seq, str) or len(seq) != len(WT) or any(a not in AA for a in seq):
        raise ValueError(f"只支持 {len(WT)} aa 的 GB1 B1-domain 标准序列。")
    if any(a != b for p, (a, b) in enumerate(zip(seq, WT), 1) if p not in POSITIONS):
        raise ValueError("模型仅在 GB1 的 39/40/41/54 位点训练，不能预测其他位点或蛋白。")
    return validate_key("".join(seq[p-1] for p in POSITIONS))

def mutations(key):
    validate_key(key)
    return [f"{w}{p}{a}" for p,w,a in zip(POSITIONS,WT_KEY,key) if a != w]

def mutation_count(key):
    return sum(a != w for a,w in zip(key,WT_KEY))

def key_from_mutations(text):
    if text.strip().upper() in ("WT", "VDGV"):
        return WT_KEY
    key = list(WT_KEY)
    seen = set()
    for token in re.split(r"[:,;\s]+", text.strip().upper()):
        match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", token)
        if not match:
            raise ValueError(f"无法解析突变：{token}")
        wt, pos, aa = match.groups()
        pos = int(pos)
        if pos not in POSITIONS or pos in seen or wt != WT[pos-1] or aa not in AA:
            raise ValueError(f"位点、野生型残基或氨基酸非法：{token}")
        key[POSITIONS.index(pos)] = aa
        seen.add(pos)
    return "".join(key)

def conservative_fraction(key):
    changed = [(w,a) for w,a in zip(WT_KEY,key) if w != a]
    return sum(GROUPS[w] == GROUPS[a] for w,a in changed) / max(1,len(changed))

def all_keys():
    return ("".join(x) for x in product(AA,repeat=4))
