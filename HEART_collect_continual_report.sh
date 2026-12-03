#!/usr/bin/env bash
# Read-only input audit. Writes only a timestamped local report, never submits jobs.
set -u
ROOT="$HOME/heart_liver/model_train/heart-molecular-pretraining"
P=/project/yli4/ypan
L="$P/lipid_library/lnpdb_heart"
OUT="$HOME/heart_liver/model_train/HEART_continual_report_$(date +%Y%m%d_%H%M%S).txt"
cd "$ROOT/model/pretrain" || exit 1
export PYTHONNOUSERSITE=1
export HEART_REPORT_LNPDB="$L" HEART_REPORT_PROJECT="$P"
section() { printf '\n========== %s ==========\n' "$*"; }
run() { "$@"; local rc=$?; printf '\nEXIT_CODE=%s\n' "$rc"; return 0; }
{
section 'Environment and source'
date; hostname; pwd; command -v python; python --version
printf 'CONDA_DEFAULT_ENV=%s\n' "${CONDA_DEFAULT_ENV:-unset}"
for v in HEART_REPO CMRI_MODEL_REPO CMRI_UGI_SPLITS CMRI_UGI_3D_VIEW CMRI_LNPDB_SPLITS CMRI_LNPDB_3D_VIEW CMRI_LNPDB_HOLDOUT; do printf '%s=%s\n' "$v" "${!v-<unset>}"; done
ls -l scripts/continual*sh scripts/heart_continual_arm_lib.sh tools/check_lnpdb_readiness.py ../unimol/data/source_weighted_dataset.py ../unimol/tasks/unimol_contrastive_lipid_sources.py
section 'Arm A smoke configuration and preflight (no submit)'
run env -u CMRI_LNPDB_SPLITS -u CMRI_LNPDB_3D_VIEW -u CMRI_LNPDB_HOLDOUT -u CMRI_LNPDB_IDENTITIES bash scripts/continual_virtual_only.sh --smoke 200 --check
section 'Arm B smoke configuration and preflight (no submit)'
run env CMRI_LNPDB_SPLITS="$L/lmdb_full/splits.json" bash scripts/continual_virtual_lnpdb.sh --smoke 200 --check
section 'Slurm jobs and recent accounting'
run squeue -u "$USER"
run sacct -u "$USER" -S "$(date -d '2 days ago' +%F)" -X -o JobID,JobName%50,State,ExitCode,Elapsed,NodeList%24
section 'Recent continual job logs (last 120 lines each)'
python - <<'PY'
from pathlib import Path
import os
p=Path(os.environ['HEART_REPORT_PROJECT'])/'runs/h200/CMRI_model/slurm'
files=sorted([x for x in p.glob('*') if x.is_file() and x.suffix in ('.out','.err') and ('ugi' in x.name.lower() or 'continual' in x.name.lower())],key=lambda x:x.stat().st_mtime,reverse=True)[:8]
for f in files:
    print('\n---',f,'---',flush=True)
    from subprocess import run
    run(['tail','-n','120',str(f)])
if not files: print('No matching job logs found.')
PY
section 'Existing QC, split, index and holdout file inventory'
for d in "$L" "$P/lipid_library/lmdb" "$P/audits" "$P/heart_evaluation" "$HOME/heart_liver/model_train/validation/evidence"; do
    if [ -d "$d" ]; then
        echo "--- $d ---"
        find "$d" -type f \( -iname '*3d*view*.json' -o -iname '*holdout*' -o -iname '*reserved*' -o -iname '*1056*' -o -name 'splits.json' -o -name 'manifest.json' -o -name 'library_ready.json' -o -name 'quality_report.json' -o -name 'verification.json' -o -name '*_records.csv' -o -name 'receipt.json' -o -name '*finalize*summary.json' -o -name 'preparation_report.json' \) ! -path '*/.git/*' | sort | awk 'NR<=300{print} END{if(NR>300) print "[inventory truncated; total " NR "]"}'
    fi
done
section 'Legacy LNPDB reports and shard receipts'
python - <<'PY'
from pathlib import Path
import os,json
p=Path(os.environ['HEART_REPORT_LNPDB'])
files=[p/'lmdb_full'/n for n in ('splits.json','verification.json','manifest.json','quality_report.json','library_ready.json')]+[p/'prepared/preparation_report.json']+sorted((p/'reports').glob('*summary.json'))+sorted((p/'lmdb_full').glob('shard-*/receipt.json'))
for f in files:
    print('\n---',f,'---')
    if not f.is_file(): print('MISSING'); continue
    try: print(json.dumps(json.loads(f.read_text()),indent=2,ensure_ascii=True))
    except Exception as e: print(type(e).__name__,str(e))
PY
section 'Full LNPDB per-record audit (CPU, readonly, no conformer generation)'
python -u - <<'PY'
import os,json,csv,hashlib,pickle
from pathlib import Path
from collections import Counter
import lmdb,numpy as np
p=Path(os.environ['HEART_REPORT_LNPDB']); root=p/'lmdb_full'
s=json.loads((root/'splits.json').read_text())
prepared=p/'prepared/lnpdb_unique_prepared.csv'
expected={}; prep_conflicts=0
if prepared.is_file():
    with prepared.open(newline='') as f:
        for r in csv.DictReader(f):
            key=r['molecule_id']; val=(r['smiles'],r['split'])
            if key in expected: prep_conflicts+=1
            expected[key]=val
else: print('Prepared identity index MISSING')
print('Prepared identities:',len(expected),'duplicate rows:',prep_conflicts)
ids={x:set() for x in ('train','valid')}; smiles={x:set() for x in ids}; totals={x:Counter() for x in ids}; hist={x:Counter() for x in ids}; errors=Counter()
for split in ids:
    for rel in s[split]:
        lp=root/rel; stats=Counter(); h=Counter(); env=None
        try:
            rp=lp.parent/'receipt.json'; rec=json.loads(rp.read_text()); declared=next(x for x in rec['lmdbs'] if x['path']==rel)
            index=lp.parent/(split+'_records.csv')
            with index.open(newline='') as f: rows=list(csv.DictReader(f))
            env=lmdb.open(str(lp),subdir=False,readonly=True,lock=False,readahead=False,meminit=False,max_readers=4)
            with env.begin() as txn:
                n=txn.stat()['entries']; stats['lmdb_records']=n; stats['csv_records']=len(rows)
                if n!=len(rows) or n!=declared['n_records']: stats['count_mismatch']+=1
                keys=set()
                for row in rows:
                    try:
                        k=int(row['key']); ident=row['molecule_id']; smi=row['smiles']; a=int(row['n_3d_success']); b=int(row['n_2d_filled']); d=int(row['n_distinct_3d'])
                        if k in keys: stats['duplicate_key']+=1
                        keys.add(k)
                        if ident in ids[split]: stats['duplicate_identity']+=1
                        if smi in smiles[split]: stats['duplicate_smiles']+=1
                        ids[split].add(ident); smiles[split].add(smi)
                        if hashlib.sha256(smi.encode()).hexdigest()[:20]!=ident: stats['identity_hash_mismatch']+=1
                        if expected and expected.get(ident)!=(smi,split): stats['prepared_identity_or_split_mismatch']+=1
                        h[a]+=1; stats['real_3d_slots']+=a; stats['fallback_2d_slots']+=b
                        if not (1<=a<=10 and 0<=b<=9 and a+b==10 and 1<=d<=a): stats['invalid_slot_counts']+=1
                        if a<rec['min_3d'] or d<rec['min_distinct_3d']: stats['below_original_minimum']+=1
                        raw=txn.get(str(k).encode('ascii'))
                        if raw is None: stats['missing_lmdb_key']+=1; continue
                        obj=pickle.loads(raw) # trusted local HEART-produced LMDB only
                        if obj.get('smi')!=smi: stats['lmdb_smiles_mismatch']+=1
                        coords=obj['coordinates']; atoms=obj['atoms']
                        if len(coords)!=10 or any(np.asarray(c).shape!=(len(atoms),3) or not np.isfinite(c).all() for c in coords): stats['invalid_coordinates']+=1
                    except Exception as e:
                        stats['record_errors']+=1; errors[type(e).__name__]+=1
                if keys!=set(range(n)): stats['noncontiguous_csv_keys']+=1
            # Confirm bytes agree with the historical builder receipt.
            sha=hashlib.sha256()
            with lp.open('rb') as f:
                for chunk in iter(lambda:f.read(4<<20),b''): sha.update(chunk)
            if sha.hexdigest()!=declared['sha256']: stats['lmdb_sha_mismatch']+=1
            else: stats['lmdb_sha_match']+=1
        except Exception as e:
            stats['shard_errors']+=1; errors[type(e).__name__]+=1; print('SHARD ERROR',rel,type(e).__name__,str(e))
        finally:
            if env is not None: env.close()
        totals[split].update(stats); hist[split].update(h)
        print(split,rel,dict(stats),'3d_histogram',dict(sorted(h.items())))
for split in ids:
    print('\nTOTAL',split,dict(totals[split])); print('unique identities',len(ids[split]),'unique stored SMILES',len(smiles[split])); print('real 3D count histogram (from writer CSV)',dict(sorted(hist[split].items())))
print('TRAIN/VALID exact ID overlap:',len(ids['train'] & ids['valid']))
print('TRAIN/VALID exact stored SMILES overlap:',len(smiles['train'] & smiles['valid']))
print('Exception type counts:',dict(errors))
print('NOTE: checks writer-reported 3D counts and coordinate integrity; does not prove 3D generation provenance independently, publication holdout, reserved 1056 exclusion, General overlap, or new QC readiness.')
PY
printf '\nAUDIT_EXIT_CODE=%s\n' "$?"
section 'Available legacy data-preparation utilities'
run python -m lipid_library.prepare_3d_view --help
run python tools/check_lnpdb_readiness.py --help
section 'END OF REPORT'
date
} > "$OUT" 2>&1
printf 'Report saved: %s\n' "$OUT"
