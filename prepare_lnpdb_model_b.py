#!/usr/bin/env python3
"""One-pass LNPDB min6 preparation + exact-identity audits. No GPU training.
Run in heart_gpu at the HEART repository. Original LMDBs and Model A are read-only.
"""
import argparse, csv, hashlib, importlib.util, json, os, pickle, shlex, subprocess, sys, tempfile, fcntl, traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from bisect import bisect_left
from datetime import datetime, timezone

ROOT = Path('/project/yli4/ypan/lipid_library/lnpdb_heart')
REPO = Path.home() / 'heart_liver/model_train/heart-molecular-pretraining'
UGI = ROOT.parent / 'lmdb/splits.json'
UGI_V2 = ROOT.parent / 'ugi_molecular_split_v2/molecular_split.json'
UGI_V2_SHA = 'd844e3e6f154bf0b3f39bede8495af25797c02286fa3bed7dc79d4e707b591da'
GENERAL = Path('/project/yli4/ypan/UniMolReference/ligand_data/ligands')
EXPECTED = {'train': 9709, 'valid': 498}
ORIGINAL = {'train': 10311, 'valid': 533}
MIN_DISTINCT = 6


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def open_db(path):
    import lmdb
    return lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                     readahead=False, meminit=False, max_readers=64)


def n_entries(path):
    with open_db(path) as e:
        with e.begin() as t:
            return t.stat()['entries']


def canonical(s):
    from rdkit import Chem
    if not isinstance(s, str) or not s.strip():
        return None
    try:
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m is not None else None
    except Exception:
        return None


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).digest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prepare(root, repo, dictionary):
    import lmdb
    import numpy as np
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, str(repo / 'model/pretrain'))
    from lipid_library.conformers import n_distinct
    from lipid_library.validate_lmdb import check_lmdb
    source = root / 'lmdb_full'
    dest = root / 'lmdb_qc_min6'
    source_splits = read(source / 'splits.json')
    need(source_splits.get('complete') is True and not source_splits.get('smoke'), 'Original LNPDB is not finalized production data')
    prep = root / 'prepared/lnpdb_unique_prepared.csv'
    prep_sha, dict_sha = sha(prep), sha(dictionary)
    prepared_rows = rows(prep)
    prepared = {r['molecule_id']: r for r in prepared_rows}
    need(len(prepared) == len(prepared_rows), 'Duplicate prepared molecule IDs')
    vocab = {l.split()[0] for l in dictionary.read_text().splitlines() if l.split()}
    fingerprints = {'source_splits_sha256': sha(source / 'splits.json'),
                    'prepared_sha256': prep_sha, 'dictionary_sha256': dict_sha,
                    'threshold': MIN_DISTINCT, 'recovery_included': False}
    # Authenticate all original LMDBs against original writer receipts before copying.
    descriptors = []
    for i in range(16):
        sd = source / f'shard-{i:05d}'
        rp = sd / 'receipt.json'
        r = read(rp)
        need(r['shard_id'] == i and r['num_shards'] == 16 and not r['smoke'], f'Bad original receipt: {rp}')
        need(r['source_prepared_sha256'] == prep_sha and r['real_dict_sha256'] == dict_sha, f'Input/dictionary mismatch: {rp}')
        for x in r['lmdbs']:
            rel, split = x['path'], x['split']
            need(split in ORIGINAL and rel == f'shard-{i:05d}/{split}.lmdb', f'Unexpected source descriptor {x}')
            p = source / rel
            need(sha(p) == x['sha256'], f'Original LMDB hash mismatch: {p}')
            cp = p.parent / f'{split}_records.csv'
            descriptors.append((rel, split, int(x['n_records']), x['sha256'], sha(cp), sha(rp)))
    for split in ORIGINAL:
        need(set(source_splits[split]) == {x[0] for x in descriptors if x[1] == split}, f'Original split/receipt mismatch: {split}')
    fingerprints['original_files'] = [list(x) for x in descriptors]
    if dest.exists():
        manifest = read(dest / 'manifest.json')
        need(manifest['source_fingerprints'] == fingerprints, f'Existing {dest} does not match current inputs; not overwriting')
        view = read(dest / 'final_dataset_view.json')
        for fn, k in [('manifest.json','source_manifest_sha256'),('splits.json','source_splits_sha256'),('quality_report.json','source_quality_report_sha256')]:
            need(sha(dest / fn) == view[k], f'Existing output hash mismatch: {fn}')
        need(view['source_lmdb_dir'] == str(dest.resolve()) and view['data_index_validated'] is True, 'Existing view invalid')
        need(len(manifest['shards']) == len(view['shards']) == 32, 'Existing manifest/index shard count mismatch')
        for s, v in zip(manifest['shards'], view['shards']):
            need(s['lmdb'] == v['lmdb'], 'Existing index/manifest mismatch')
            p = dest / s['lmdb']
            cp = p.parent / (s['split'] + '_records.csv')
            need(sha(p) == s['lmdb_sha256'] and sha(cp) == s['records_csv_sha256'] and sha(dest / v['index']) == v['index_sha256'], f'Existing shard changed: {p}')
            need(len((dest / v['index']).read_bytes()) == n_entries(p) == s['n_records'], f'Existing shard/index count mismatch: {p}')
        need((dest / 'library_ready.json').is_file() and read(dest / 'verification.json')['status'] == 'PASS', 'Existing local QC not certified')
        print('Reusing hash-verified filtered dataset:', dest, flush=True)
        return dest
    tmp = Path(tempfile.mkdtemp(prefix='.lmdb_qc_min6_', dir=root))
    (tmp / 'slot_counts').mkdir()
    original_seen = {'train': set(), 'valid': set()}
    canon_seen = {'train': set(), 'valid': set()}
    counts, before, slots = Counter(), Counter(), Counter()
    manifest_rows, index_rows, checked = [], [], []
    fields = ['key','molecule_id','smiles','n_3d_success','n_distinct_3d','n_2d_filled','source_key']
    for rel, split, expected, old_sha, csv_sha, receipt_sha in descriptors:
        old = source / rel
        rr = rows(old.parent / f'{split}_records.csv')
        need(len(rr) == expected and {r['key'] for r in rr} == {str(i) for i in range(expected)}, f'CSV keys/count invalid: {old}')
        rr.sort(key=lambda r: int(r['key']))
        new = tmp / rel
        new.parent.mkdir(exist_ok=True)
        selected, idx = [], bytearray()
        with open_db(old) as oldenv, lmdb.open(str(new), subdir=False, map_size=max(1 << 30, old.stat().st_size * 4), max_readers=16) as newenv:
            with oldenv.begin() as ot, newenv.begin(write=True) as nt:
                need(ot.stat()['entries'] == expected, f'LMDB count mismatch: {old}')
                for r in rr:
                    key, mid, smi = r['key'], r['molecule_id'], r['smiles']
                    need(mid not in original_seen[split], f'Duplicate original identity: {mid}')
                    original_seen[split].add(mid)
                    need(mid in prepared and prepared[mid]['split'] == split and prepared[mid]['smiles'] == smi, f'Original identity assignment mismatch: {mid}')
                    need(hashlib.sha256(smi.encode()).hexdigest()[:20] == mid, f'Original identity hash mismatch: {mid}')
                    raw = ot.get(key.encode('ascii'))
                    need(raw is not None, f'Missing record: {old}:{key}')
                    rec = pickle.loads(raw)
                    need(rec['smi'] == smi and len(rec['coordinates']) == 10, f'Record/metadata mismatch: {old}:{key}')
                    n, d, pad = (int(r[k]) for k in ('n_3d_success','n_distinct_3d','n_2d_filled'))
                    need(1 <= d <= n <= 10 and n + pad == 10, f'Invalid slot accounting: {mid}')
                    before[split] += 1
                    if d < MIN_DISTINCT:
                        continue
                    atoms = list(rec['atoms'])
                    coords = [np.asarray(c) for c in rec['coordinates']]
                    need(atoms and set(atoms) <= vocab and sum(a != 'H' for a in atoms) <= 256, f'Atom QC failed: {mid}')
                    need(all(c.shape == (len(atoms),3) and c.dtype == np.float32 and np.isfinite(c).all() for c in coords), f'Coordinate QC failed: {mid}')
                    flat = [float(np.abs(c[:,2]).max()) < 1e-6 for c in coords]
                    need(not any(flat[:n]) and all(flat[n:]), f'3D-prefix/2D-suffix mismatch: {mid}')
                    need(n_distinct(coords[:n]) == d, f'Distinct 3D count mismatch: {mid}')
                    m = Chem.MolFromSmiles(smi)
                    need(m is not None, f'RDKit sanitization failed: {mid}')
                    csm = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                    need(csm not in canon_seen[split], f'Duplicate canonical molecule: {mid}')
                    canon_seen[split].add(csm)
                    mh = AllChem.AddHs(m)
                    need([a.GetSymbol() for a in mh.GetAtoms()] == atoms, f'2D atom alignment failed: {mid}')
                    AllChem.Compute2DCoords(mh)
                    twod = mh.GetConformer().GetPositions()
                    need(twod.shape == (len(atoms),3) and np.isfinite(twod).all(), f'Runtime 2D generation failed: {mid}')
                    newkey = str(len(selected))
                    need(nt.put(newkey.encode('ascii'), raw, overwrite=False), f'New key collision: {newkey}')
                    selected.append({**r, 'key':newkey, 'source_key':key})
                    idx.append(n)
                    counts[split] += 1
                    slots['real_3d'] += n
                    slots['stored_padding'] += pad
        need(selected, f'No retained records in {rel}')
        lock = Path(str(new) + '-lock')
        if lock.exists(): lock.unlink()
        csvout = new.parent / f'{split}_records.csv'
        with csvout.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(selected)
        ip = tmp / 'slot_counts' / (new.parent.name + '_' + split + '.bin')
        ip.write_bytes(idx)
        acc = {i:(10,int(r['n_3d_success']),int(r['n_2d_filled'])) for i,r in enumerate(selected)}
        qc = check_lmdb(str(new), dict_symbols=vocab, check_all=True, max_atoms=256, expect_slots=10, only_polar=0, accounting=acc, store_2d=False)
        need(not qc['problems'] and qc['n_checked'] == qc['n_records'] == len(idx), f'Filtered LMDB verifier failed: {rel}: {qc["problems"][:5]}')
        # Re-read every new key and compare against its original bytes and sidecar.
        with open_db(new) as ne, open_db(old) as oe:
            with ne.begin() as nt, oe.begin() as ot:
                for j,r in enumerate(selected):
                    raw = nt.get(str(j).encode('ascii'))
                    need(raw == ot.get(r['source_key'].encode('ascii')) and len(pickle.loads(raw)['coordinates']) == 10 and idx[j] == int(r['n_3d_success']), f'Copy/index verification failed: {rel}:{j}')
        m = {'lmdb':rel,'split':split,'n_records':len(idx),'lmdb_sha256':sha(new),'records_csv_sha256':sha(csvout),'source_lmdb_sha256':old_sha}
        manifest_rows.append(m)
        index_rows.append({'lmdb':rel,'index':str(ip.relative_to(tmp)),'index_sha256':sha(ip),'n_records':len(idx),'lmdb_manifest_sha256':m['lmdb_sha256'],'records_csv_sha256':m['records_csv_sha256']})
        checked.append({'path':rel,'n_records':len(idx),'n_checked':len(idx),'n_problems':0})
        print(f'Prepared {rel}: {len(idx)}/{expected} retained', flush=True)
    need(dict(before) == ORIGINAL and dict(counts) == EXPECTED, f'Unexpected counts: original={dict(before)}, retained={dict(counts)}')
    need(not (original_seen['train'] & original_seen['valid']) and not (canon_seen['train'] & canon_seen['valid']), 'Internal train/valid identity overlap')
    manifest = {'complete':True,'smoke':False,'kind':'LNPDB original-only min6 filtered library','source_fingerprints':fingerprints,'n_records':sum(counts.values()),'n_shards':len(manifest_rows),'shards':manifest_rows}
    write(tmp/'manifest.json',manifest)
    splits = {'complete':True,'smoke':False,'source':'LNPDB IL_SMILES structural-only; original only; min6','train':[m['lmdb'] for m in manifest_rows if m['split']=='train'],'valid':[m['lmdb'] for m in manifest_rows if m['split']=='valid'],'n_records':sum(counts.values()),'n_train':counts['train'],'n_valid':counts['valid'],'n_shards':16,'coordinate_slots_per_record':[10],'stored_2d_conformer':False,'manifest_sha256':sha(tmp/'manifest.json'),'is_structural_family_holdout':False}
    write(tmp/'splits.json',splits)
    quality = {'status':'PASS','criteria':{'min_distinct_3d':6,'min_successful_3d':6,'max_heavy_atoms':256,'stored_slots':10,'no_internal_identity_overlap':True,'all_selected_records_verified':True},'exceeded':[],'before':dict(before),'retained':dict(counts),'excluded':sum(before.values())-sum(counts.values()),'geometry':dict(slots),'padding_policy':'Stored 2D padding retained on disk; excluded by verified prefix index before sampling.','recovery_included':False}
    write(tmp/'quality_report.json',quality)
    write(tmp/'verification.json',{'status':'PASS','n_train_unique':counts['train'],'n_valid_unique':counts['valid'],'checked':checked,'problems':[]})
    view = {'kind':'LNPDB_min6_3d_prefix_index','source_lmdb_dir':str(dest.resolve()),'source_manifest_sha256':sha(tmp/'manifest.json'),'source_splits_sha256':sha(tmp/'splits.json'),'source_quality_report_sha256':sha(tmp/'quality_report.json'),'data_index_validated':True,'all_molecules_with_ge_1_3d_kept':True,'scope_note':'All records of the NEW min6-filtered source retained by the index; not a claim about all original LNPDB molecules.','coordinate_selection':'coordinates[:n_3d_success]','no_new_conformers_generated':True,'shards':index_rows}
    write(tmp/'final_dataset_view.json',view)
    write(tmp/'library_ready.json',{'status':'PASS','scope':'Local filtered LNPDB integrity and conformer QC only; external holdout not certified by this receipt.','criteria':quality['criteria'],'manifest_sha256':sha(tmp/'manifest.json'),'quality_report_sha256':sha(tmp/'quality_report.json'),'view_sha256':sha(tmp/'final_dataset_view.json')})
    # New directory only; never overwrite the original LMDB or recovery.
    need(not dest.exists(), f'Output appeared during preparation: {dest}')
    tmp.rename(dest)
    print('Filtered library and 3D index complete:', dest, flush=True)
    return dest


def scan_block(task):
    """Read actual LMDB records and produce canonical hash streams for one block."""
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    path, start, stop, selected, default_split = task
    selected = set(selected)
    data = {'train':bytearray(),'valid':bytearray()}
    count = Counter(); invalid = Counter()
    with open_db(path) as env:
        with env.begin() as txn:
            for i in range(start,stop):
                split = ('valid' if i in selected else 'train') if default_split == 'ugi' else default_split
                count[split] += 1
                raw = txn.get(str(i).encode('ascii'))
                need(raw is not None, f'Missing source key: {path}:{i}')
                rec = pickle.loads(raw)
                smi = next((rec[k] for k in ('smi','smiles','canonical_smiles','SMILES','Smiles') if isinstance(rec.get(k),str) and rec[k]), None)
                c = canonical(smi)
                if c is None: invalid[split] += 1
                else: data[split].extend(digest(c))
    return {s:bytes(b) for s,b in data.items()}, dict(count), dict(invalid)


def stat_sig(path):
    p = Path(path).resolve(); st = p.stat()
    return [str(p),st.st_size,st.st_mtime_ns,st.st_ino,st.st_dev]


def make_cache(cache, name, sig, tasks, workers, expected):
    cache.mkdir(parents=True,exist_ok=True)
    meta_path = cache / (name + '.json')
    files = {s:cache/f'{name}_{s}.sha256.bin' for s in expected}
    if meta_path.exists():
        m = read(meta_path)
        if m.get('signature') == sig and m.get('counts') == expected and all(p.is_file() and sha(p) == m['files'][s]['sha256'] for s,p in files.items()):
            print('Reusing identity index:',name,flush=True); return m,files
    tmp = Path(tempfile.mkdtemp(prefix='.'+name+'_',dir=cache))
    handles = {s:(tmp/p.name).open('wb') for s,p in files.items()}
    counts, invalid = Counter(), Counter()
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,(data,c,bad) in enumerate(pool.map(scan_block,tasks,chunksize=1),1):
                counts.update(c); invalid.update(bad)
                for s,h in handles.items(): h.write(data[s])
                if i % 100 == 0 or i == len(tasks): print(f'{name}: {i}/{len(tasks)} blocks; {sum(counts.values()):,} records',flush=True)
    finally:
        for h in handles.values(): h.close()
    need({s:counts[s] for s in expected} == expected, f'{name} audit record count mismatch: {counts}')
    for s,p in files.items():
        q = tmp/p.name
        need(q.stat().st_size == 32*(counts[s]-invalid[s]), f'{name} hash stream size mismatch')
        os.replace(q,p)
    tmp.rmdir()
    m = {'signature':sig,'counts':expected,'unparseable':{s:invalid[s] for s in expected},'files':{s:{'path':str(p),'sha256':sha(p)} for s,p in files.items()}}
    write(meta_path,m)
    return m,files


def match_file(path, targets):
    hits = {name:set() for name in targets}; counts = Counter()
    # One sequential pass through an already canonicalized hash file.
    reverse = {}
    for name, values in targets.items():
        for k in values: reverse.setdefault(k,[]).append(name)
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(32*262144),b''):
            need(len(b)%32==0,'Truncated identity hash stream')
            for i in range(0,len(b),32):
                k=b[i:i+32]
                for name in reverse.get(k,()): hits[name].add(k); counts[name]+=1
    return {name:{'matched_unique_hashes':len(hits[name]),'matched_records':counts[name],'examples_sha256':sorted(k.hex() for k in hits[name])[:20]} for name in targets}


def lnpdb_sets(dest):
    result={s:set() for s in EXPECTED}
    for s in EXPECTED:
        for p in sorted(dest.glob(f'shard-*/{s}_records.csv')):
            for r in rows(p):
                c=canonical(r['smiles']); need(c is not None,'Unexpected invalid filtered LNPDB identity')
                result[s].add(digest(c))
        need(len(result[s])==EXPECTED[s],'Filtered canonical identity count mismatch')
    need(not result['train'] & result['valid'],'Filtered LNPDB identity overlap')
    return result


def reserved_set(path):
    if path is None: return None,{'status':'UNRESOLVED','reason':'No confirmed reserved experimental SMILES file supplied. Cached source identity indices can be reused later.'}
    path=Path(path).resolve()
    if not path.is_file(): return None,{'status':'UNRESOLVED','reason':f'Reserved file not found: {path}'}
    with path.open(encoding='utf-8-sig',newline='') as f:
        head=f.read(8192); f.seek(0)
        if ',' in head or '\t' in head:
            dialect=csv.Sniffer().sniff(head,delimiters=',\t')
            r=csv.DictReader(f,dialect=dialect)
            field=next((k for k in (r.fieldnames or []) if k.strip().lower() in {'smiles','smi','canonical_smiles','il_smiles'}),None)
            need(field is not None,'Reserved CSV needs a SMILES column')
            values=[x.get(field,'') for x in r]
        else:
            values=[l.strip() for l in f if l.strip() and not l.startswith('#')]
            if values and values[0].lower() in {'smiles','smi','canonical_smiles','il_smiles'}:values.pop(0)
    canon=[canonical(v) for v in values]
    hashes={digest(v) for v in canon if v is not None}
    bad=sum(v is None for v in canon)
    info={'path':str(path),'sha256':sha(path),'rows':len(values),'unique_canonical_identities':len(hashes),'unparseable':bad,'status':'LIST_VERIFIED' if len(hashes)==1056 and bad==0 else 'UNRESOLVED'}
    return hashes,info


def verify_loader(loader, dest, report, partition, general):
    import numpy as np
    splits = read(dest/'splits.json')
    view = read(dest/'final_dataset_view.json')
    by_rel = {r['lmdb']:r for r in view['shards']}
    paths = {s:[str((dest/r).resolve()) for r in splits[s]] for s in ('train','valid')}
    def indices(split):
        return {str((dest/r).resolve()):(dest/by_rel[r]['index']).read_bytes() for r in splits[split]}
    train_idx, valid_idx = indices('train'), indices('valid')
    # Use the repository's REAL source-weighted sampler with the actual Model A v2
    # partition. This is a CPU data-loader test, not a launcher dry-run or GPU job.
    n_general = n_entries(general/'train.lmdb')
    g, _ = loader.derive_general_replay_fraction(n_general, partition['n_train'], general_weight=0.5, virtual_weight=1.0)
    v, l, g = loader.arm_presentation_fractions(g, 0.05)
    spec = [dict(name='general',lmdbs=[str(general/'train.lmdb')],fraction=g),
            dict(name='lnpdb',lmdbs=paths['train'],fraction=l),
            dict(name='virtual',lmdbs=partition['paths'],fraction=v,exclude_ordinals=partition['validation_ordinals'])]
    ds = loader.SourceWeightedLMDBDataset(spec, group_size=448, n_groups=5, seed=1, three_d_counts={'lnpdb':train_idx})
    checked = 0; batches=[]
    try:
        for b in range(5):
            counts=Counter()
            for i in range(b*448,(b+1)*448):
                source, shard, key=ds.locate(i)
                name=ds.source_names[source]; counts[name]+=1
                if name=='lnpdb':
                    rec=ds[i]; expected=train_idx[ds.db_paths[shard]][key]
                    need(len(rec['coordinates'])==expected and 6<=expected<=10 and all(float(np.abs(c[:,2]).max())>=1e-6 for c in rec['coordinates']), 'Actual training sampler returned incorrect LNPDB 3D prefix')
                    checked+=1
            need(sum(counts.values())==448 and counts['lnpdb'] in (22,23),'Incorrect mixed-batch composition')
            batches.append(dict(counts))
    finally: ds.close()
    valid=loader.ConcatLMDBDataset(paths['valid'],name='valid_lnpdb',three_d_counts={i:valid_idx[p] for i,p in enumerate(paths['valid'])})
    try:
        need(len(valid)==EXPECTED['valid'],'Actual validation loader count mismatch')
        for i in range(len(valid)):
            _, shard, key=valid.locate(i)
            rec=valid[i]; expected=valid_idx[valid.db_paths[shard]][key]
            need(len(rec['coordinates'])==expected and 6<=expected<=10 and all(float(np.abs(c[:,2]).max())>=1e-6 for c in rec['coordinates']), 'Actual validation loader returned incorrect LNPDB 3D prefix')
    finally: valid.close()
    write(report/'loader_check.json',{'status':'PASS','kind':'Actual repository CPU source sampler and LNPDB validation loader; not a GPU smoke test','fractions':{'general':g,'ugi':v,'lnpdb':l},'batch_counts':batches,'lnpdb_training_records_checked':checked,'lnpdb_validation_records_checked':EXPECTED['valid'],'note':'LNPDB 3D prefix verified before intentional training-time 2D augmentation. Ugi uses the actual v2 exclusion ordinals; this test does not revalidate the separate existing Ugi 3D view.'})
    print('Actual mixed-source sampler and LNPDB 3D loader: PASS',flush=True)


def audit(args,dest,report):
    from rdkit import rdBase, RDLogger
    RDLogger.DisableLog('rdApp.*')
    lnp=lnpdb_sets(dest)
    # The actual materialized LNPDB validation identity list, NOT a publication holdout.
    held=report/'lnpdb_validation_identity_hashes.txt'
    held.write_text('\n'.join(sorted(x.hex() for x in lnp['valid']))+'\n')
    write(report/'lnpdb_internal_holdout.json',{'train_exclusion_verified':True,'holdout_is_proposal_only':False,'scope':'Actual filtered LNPDB train vs validation canonical identities only; not a publication/scaffold holdout or reserved experimental test set.','n_train':len(lnp['train']),'n_valid':len(lnp['valid']),'overlap':0,'validation_identity_hashes':str(held),'validation_identity_hashes_sha256':sha(held),'splits_sha256':sha(dest/'splits.json')})
    reserved, resinfo=reserved_set(args.reserved)
    cache=args.root/'model_b_identity_cache_v2'
    loader=load_module(args.repo/'model/unimol/data/source_weighted_dataset.py','heart_source_weighted_audit')
    p=loader.load_ugi_molecular_split(str(args.ugi_splits),str(args.ugi_v2),UGI_V2_SHA)
    verify_loader(loader,dest,report,p,args.general)
    order=sorted(int(x) for x in p['validation_ordinals'])
    tasks=[]; off=0
    for path,n in zip(p['paths'],p['sizes']):
        a,b=bisect_left(order,off),bisect_left(order,off+n)
        tasks.append((path,0,n,tuple(x-off for x in order[a:b]),'ugi')); off+=n
    sig={'kind':'actual LMDB numeric-key scan','rdkit':rdBase.rdkitVersion,'split_sha256':sha(args.ugi_splits),'manifest_sha256':sha(args.ugi_splits.parent/'manifest.json'),'molecular_split_sha256':p['sha256'],'file_stats':[stat_sig(x) for x in p['paths']]}
    um,uf=make_cache(cache,'ugi_v2',sig,tasks,args.workers,{'train':p['n_train'],'valid':p['n_valid']})
    need(sig['file_stats']==[stat_sig(x) for x in p['paths']] and sig['split_sha256']==sha(args.ugi_splits) and p['sha256']==sha(args.ugi_v2),'Ugi source changed during audit')
    gm,gf={},{}
    for s in ('train','valid'):
        path=args.general/(s+'.lmdb'); n=n_entries(path)
        tasks=[(str(path),i,min(i+50000,n),(),s) for i in range(0,n,50000)]
        signature={'kind':'actual LMDB numeric-key scan','rdkit':rdBase.rdkitVersion,'file_stat':stat_sig(path)}
        m,f=make_cache(cache,'general_'+s,signature,tasks,args.workers,{s:n})
        need(signature['file_stat']==stat_sig(path),'General source changed during audit')
        gm[s]=m; gf[s]=f[s]
    targets_train={'LNPDB_validation':lnp['valid'],'LNPDB_training_context':lnp['train']}
    if reserved is not None: targets_train['reserved_experimental']=reserved
    findings={}
    for name,path,bad,targets in [('Ugi_train',uf['train'],um['unparseable']['train'],targets_train),('Ugi_valid',uf['valid'],um['unparseable']['valid'],{'LNPDB_training':lnp['train']}),('General_train',gf['train'],gm['train']['unparseable']['train'],targets_train),('General_valid',gf['valid'],gm['valid']['unparseable']['valid'],{'LNPDB_training':lnp['train']})]:
        findings[name]={'unparseable_records':bad,'matches':match_file(path,targets)}
    internal_reserved=len(lnp['train'] & reserved) if reserved is not None else None
    if reserved is not None: resinfo['LNPDB_train_matching_identities']=internal_reserved
    cross_hits=sum(findings[n]['matches'][t]['matched_unique_hashes'] for n,t in [('Ugi_train','LNPDB_validation'),('Ugi_valid','LNPDB_training'),('General_train','LNPDB_validation'),('General_valid','LNPDB_training')])
    unknown=sum(x['unparseable_records'] for x in findings.values())
    res_hits=None if reserved is None else internal_reserved+sum(findings[n]['matches']['reserved_experimental']['matched_unique_hashes'] for n in ('Ugi_train','General_train'))
    cross_status='OVERLAP_FOUND' if cross_hits else ('UNRESOLVED_UNPARSEABLE_SOURCE_RECORDS' if unknown else 'PASS_EXACT_MATCH')
    res_status='OVERLAP_FOUND' if res_hits else ('PASS_EXACT_MATCH' if resinfo['status']=='LIST_VERIFIED' and not (um['unparseable']['train']+gm['train']['unparseable']['train']) else 'UNRESOLVED')
    out={'scope':'LNPDB internal and cross-source validation vs training, plus optional reserved experimental identities. Does not audit pre-existing Ugi-vs-General split leakage or scaffold similarity.','matching':'SHA256 of current RDKit canonical isomeric SMILES; unparseable records reported separately.','lnpdb_internal_overlap':0,'cross_source_status':cross_status,'reserved_status':res_status,'reserved_list':resinfo,'cross_source_pair_hit_sum':cross_hits,'reserved_source_hit_sum':res_hits,'unparseable_source_records':unknown,'findings':findings,'source_counts':{'ugi':um['counts'],'general':{s:gm[s]['counts'][s] for s in gm}},'ugi_v2_sha256':p['sha256'],'identity_cache':str(cache)}
    write(report/'leakage_audit.json',out)
    return out


def run(args):
    args.root.mkdir(parents=True,exist_ok=True)
    lock=(args.root/'.model_b_prepare.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another Model B preparation is running; refusing concurrent writes')
    report=args.root/'reports'/('model_b_prepare_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    report.mkdir(parents=True)
    print('Report directory:',report,flush=True)
    result={'status':'RUNNING','local_dataset_status':'PENDING','model_a_modified':False,'training_submitted':False,'reports':str(report)}
    write(report/'FINAL_SUMMARY.json',result)
    try:
        dest=prepare(args.root,args.repo,args.general/'dict.txt')
        result.update({'local_dataset_status':'PASS','n_train':EXPECTED['train'],'n_valid':EXPECTED['valid'],'n_total':sum(EXPECTED.values()),'recovery_included':False,'min_distinct_3d':6,'dataset':str(dest),'three_d_view':str(dest/'final_dataset_view.json'),'status':'AUDIT_RUNNING'})
        write(report/'FINAL_SUMMARY.json',result)
        audit_result=audit(args,dest,report)
        command=[sys.executable,str(args.repo/'model/pretrain/tools/check_lnpdb_readiness.py'),'--splits',str(dest/'splits.json'),'--three-d-view',str(dest/'final_dataset_view.json'),'--holdout-evidence',str(report/'lnpdb_internal_holdout.json'),'--json-out',str(report/'repository_readiness.json')]
        rc=subprocess.run(command,check=False).returncode
        ok=rc==0 and audit_result['cross_source_status']=='PASS_EXACT_MATCH' and audit_result['reserved_status']=='PASS_EXACT_MATCH'
        result.update({'status':'READY_FOR_MODEL_B_SMOKE' if ok else 'REVIEW_REQUIRED_BEFORE_MODEL_B','repository_readiness_exit_code':rc,'cross_source_status':audit_result['cross_source_status'],'reserved_status':audit_result['reserved_status'],'unparseable_source_records':audit_result['unparseable_source_records'],'loader_check':'PASS'})
        if ok:
            env={'CMRI_LNPDB_SPLITS':dest/'splits.json','CMRI_LNPDB_3D_VIEW':dest/'final_dataset_view.json','CMRI_LNPDB_HOLDOUT':report/'lnpdb_internal_holdout.json','CMRI_LNPDB_IDENTITIES':EXPECTED['train']}
            (report/'model_b_env.sh').write_text('\n'.join('export '+k+'='+shlex.quote(str(v)) for k,v in env.items())+'\n')
        return 0 if ok else 2
    except Exception as exc:
        result.update({'status':'BLOCKED','error':str(exc),'error_type':type(exc).__name__})
        traceback.print_exc()
        return 1
    finally:
        write(report/'FINAL_SUMMARY.json',result)
        print('\nFINAL SUMMARY\n'+json.dumps(result,indent=2),flush=True)
        lock.close()


def submit(args):
    partition=args.partition; qos=args.qos
    if not partition:
        txt=subprocess.check_output(['sacct','-X','-n','-P','-j','1026196','--format=Partition,QOS'],text=True)
        pairs={tuple(x.strip().split('|')[:2]) for x in txt.splitlines() if x.strip() and x.strip().split('|')[0]}
        need(len(pairs)==1,'Cannot infer unique partition/QOS from recovery job 1026196; specify --partition and optional --qos')
        partition,oldq=next(iter(pairs));qos=qos or oldq
    need('gpu' not in partition.lower(),'Refusing GPU partition for CPU-only dataset audit; supply CPU --partition')
    logs=args.root/'reports'; logs.mkdir(parents=True,exist_ok=True)
    child=[sys.executable,str(Path(__file__).resolve()),'--repo',str(args.repo),'--root',str(args.root),'--ugi-splits',str(args.ugi_splits),'--ugi-v2',str(args.ugi_v2),'--general',str(args.general),'--workers',str(args.workers)]
    if args.reserved: child+=['--reserved',str(args.reserved)]
    cmd=['sbatch','--parsable','--job-name=HEART_LNPDB_min6_audit','--partition='+partition,'--cpus-per-task='+str(args.workers),'--mem='+args.mem,'--time='+args.time,'--output='+str(logs/'model_b_prepare_%j.log'),'--error='+str(logs/'model_b_prepare_%j.log')]
    if qos and qos.lower() not in ('none','n/a','unknown'):cmd+=['--qos='+qos]
    cmd+=['--wrap='+shlex.join(child)]
    print('Submitting CPU-only preparation:',shlex.join(cmd),flush=True)
    job=subprocess.check_output(cmd,text=True).strip()
    print('Submitted:',job,'\nLog:',logs/f'model_b_prepare_{job.split(";")[0]}.log',flush=True)
    return 0


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=REPO);ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--ugi-splits',type=Path,default=UGI);ap.add_argument('--ugi-v2',type=Path,default=UGI_V2);ap.add_argument('--general',type=Path,default=GENERAL)
    ap.add_argument('--reserved',type=Path,default=os.environ.get('HEART_RESERVED_SMILES'))
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--submit',action='store_true');ap.add_argument('--partition');ap.add_argument('--qos');ap.add_argument('--mem',default='24G');ap.add_argument('--time',default='1-12:00:00')
    args=ap.parse_args()
    need(1<=args.workers<=64,'Invalid worker count')
    return submit(args) if args.submit else run(args)

if __name__=='__main__':
    sys.exit(main())
