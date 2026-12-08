#!/usr/bin/env python3
"""Read-only Model A diagnostic. Run with trusted local checkpoint on a GPU allocation."""
import argparse, copy, json, sys, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # HPC layout: model_train/{validation/scripts,heart-molecular-pretraining}.
    p.add_argument('--repo', type=Path,
                   default=Path(__file__).resolve().parents[2] / 'heart-molecular-pretraining',
                   help='Model repository path (default: sibling of validation/)')
    p.add_argument('--checkpoint', type=Path, default=Path('/project/yli4/ypan/runs/h200/CMRI_model/arms/CMRI_model-continual-ugi/checkpoint_41_200000.pt'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--groups', type=int, default=8, help='Number of complete 448-molecule groups per source; 0 = all complete validation groups')
    p.add_argument('--microbatch', type=int, default=8, help='Molecules per encoder forward, not contrastive group size')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--shared-views', action='store_true', help='Optional extra shared-view run')
    a = p.parse_args()
    if a.groups < 0 or a.microbatch < 1: p.error('invalid group or microbatch count')
    sys.path.insert(0, str(a.repo.resolve() / 'model'))
    import unimol
    from unicore import tasks
    from unimol.data import Add2DConformerDataset
    from unimol.data.source_weighted_dataset import ConcatLMDBDataset
    from unimol.tasks.unimol_contrastive import PairSampledNestedDictionaryDataset
    from unimol.losses.unimol_contrastive import NT_Xent
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    if not torch.cuda.is_available(): raise RuntimeError('Run inside an allocated GPU job, not on a login node')
    torch.manual_seed(a.seed)
    # Trusted local checkpoint only; legacy Uni-Core checkpoints contain Namespace objects.
    import inspect
    kw = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    state = torch.load(str(a.checkpoint), map_location='cpu', **kw)
    args = copy.deepcopy(state['args'])
    if args.task != 'unimol_contrastive_lipid_sources': raise RuntimeError(f'Unexpected checkpoint task: {args.task}')
    if args.mode != 'train': raise RuntimeError('Expected training-mode checkpoint arguments')
    if getattr(args, 'contrastive_view_mode', None) != 'independent': raise RuntimeError('Expected independent views')
    B = int(args.batch_size)
    if B < 2: raise RuntimeError('Invalid saved batch size')
    task = tasks.setup_task(args)
    model = task.build_model(args)
    model.load_state_dict(state['model'], strict=True)
    model = model.cuda().float().eval()
    del state
    # Same reference NT-Xent implementation; score complete contrastive groups.
    criterion = NT_Xent(temperature=0.1).cuda()
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    report = {'checkpoint':str(a.checkpoint), 'repo':str(a.repo.resolve()), 'batch_size_from_training_args':B, 'temperature':0.1, 'seed':a.seed, 'microbatch':a.microbatch, 'precision':'float32', 'validation_epoch':1, 'results':{}}
    def save():
        (a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    def make_dataset(source, split, shared=False):
        paths, _ = task._source_lmdbs(source, split)
        counts = task._three_d_counts(source, paths)
        raw = ConcatLMDBDataset(paths, name=source+'_'+split, max_open_envs=getattr(args,'max_open_lmdb_envs',64), three_d_counts={i:counts[p] for i,p in enumerate(paths) if p in counts} if counts else None)
        wrapped = Add2DConformerDataset(raw,'smi','atoms','coordinates',invalid_policy=getattr(args,'invalid_smiles_policy','skip-2d'),max_invalid_fraction=getattr(args,'max_invalid_smiles_fraction',0.01))
        n,t = task._build_view(wrapped,args.seed,args.seed)
        seed2 = args.seed + args.view_seed_offset
        n2,t2 = task._build_view(wrapped,seed2,seed2) if not shared else (n,t)
        ds = PairSampledNestedDictionaryDataset({'net_input':n,'target':t},{'net_input':n2,'target':t2})
        ds.set_epoch(1)
        return raw, ds
    def encode(raw, ds, indices):
        zs0,zs1,names = [],[],[]
        with torch.inference_mode():
            for start in range(0,len(indices),a.microbatch):
                ix = indices[start:start+a.microbatch]
                samples = [ds[int(i)] for i in ix]
                batch = ds.collater(samples)
                m=len(ix)
                expected=[str(raw[int(i)]['smi']) for i in ix]
                actual=list(map(str,batch['target']['smi_name']))
                if actual != expected+expected: raise RuntimeError(f'Positive pair identity/order mismatch at index {start}')
                net={k:v.cuda() for k,v in batch['net_input'].items()}
                mask=batch['target']['tokens_target'].ne(task.dictionary.pad()).cuda()
                out=model(**net,encoder_masked_tokens=mask)
                z=out[-1].float().cpu()
                if z.ndim!=2 or len(z)!=2*m or not torch.isfinite(z).all(): raise RuntimeError('Invalid projected embeddings')
                zs0.append(z[:m]); zs1.append(z[m:]); names.extend(expected)
                if (start//a.microbatch)%64==0: print(f'  encoded {start+m}/{len(indices)}',flush=True)
        return torch.cat(zs0),torch.cat(zs1),names
    def score(z0,z1,names,order):
        losses=[]; positives=[]; negmean=[]; negmax=[]; hits=[]; chem=[]; dup=[]
        # Fingerprints are computed once per ordering, invalid SMILES excluded from chemical metric only.
        fps={}
        for s in set(names):
            mol=Chem.MolFromSmiles(s)
            fps[s]=fpgen.GetFingerprint(mol) if mol is not None else None
        for off in range(0,len(order),B):
            ix=order[off:off+B]
            if len(ix)!=B: raise RuntimeError('Incomplete group')
            u=z0[ix].cuda(); v=z1[ix].cuda()
            losses.append(float(criterion(u,v)))
            z=F.normalize(torch.cat([u,v]),dim=-1); sim=z@z.T
            row=torch.arange(2*B,device=z.device); partner=(row+B)%(2*B)
            pos=sim[row,partner]; sim[row,row]=-torch.inf; sim[row,partner]=-torch.inf
            mx=sim.max(dim=1).values
            positives.extend(pos.cpu().tolist()); negmax.extend(mx.cpu().tolist())
            negmean.extend((sim.masked_fill(~torch.isfinite(sim),0).sum(1)/(2*B-2)).cpu().tolist())
            hits.extend((pos>mx).cpu().tolist())
            sn=[names[int(i)] for i in ix]; dup.append(B-len(set(sn)))
            fs=[fps[s] for s in sn if fps[s] is not None]
            # All unique unordered pairs within each group, including identical records if present.
            total=0.; count=0
            for i in range(1,len(fs)):
                vals=DataStructs.BulkTanimotoSimilarity(fs[i],fs[:i]); total+=sum(vals); count+=len(vals)
            if count: chem.append((total,count))
        def stats(x):
            return {'mean':float(np.mean(x)), 'p05':float(np.quantile(x,.05)), 'median':float(np.median(x)), 'p95':float(np.quantile(x,.95))}
        return {'nt_xent':float(np.mean(losses)), 'per_group_loss':losses,'groups':len(losses),'positive_cosine':stats(positives),'negative_mean_cosine_per_anchor':stats(negmean),'hardest_negative_cosine':stats(negmax),'strict_top1_retrieval':float(np.mean(hits)), 'exact_smiles_duplicate_excess':sum(dup),'within_batch_morgan_tanimoto_mean':sum(t for t,c in chem)/sum(c for t,c in chem) if chem else None,'invalid_smiles_records':sum(fps[s] is None for s in names),'identity_alignment':'PASS (raw SMILES and collated view order)'}
    # Select complete contiguous validation groups across the original index order.
    raw, ds = make_dataset('virtual_ugi','valid')
    full=len(raw)//B; g=full if a.groups==0 else min(full,a.groups)
    if g<2: raise RuntimeError('Need at least two complete groups')
    block=np.linspace(0,full-1,g,dtype=int)
    valid_ix=np.concatenate([np.arange(i*B,(i+1)*B) for i in block]); n=len(valid_ix)
    perm=rng.permutation(n); original=np.arange(n)
    def run(label,raw,ds,ix,orders):
        print(f'{label}: {len(ix)} molecules',flush=True)
        z0,z1,names=encode(raw,ds,ix)
        report['results'][label]={'indices':ix.tolist(),'conditions':{}}
        for k,o in orders.items():
            result=score(z0,z1,names,o); report['results'][label]['conditions'][k]=result
            print(f"{label}/{k}: NT-Xent={result['nt_xent']:.6f}, top1={result['strict_top1_retrieval']:.4f}",flush=True); save()
        raw.close()
    run('ugi_valid',raw,ds,valid_ix,{'original_groups':original,'shuffled_same_embeddings':perm})
    raw,ds=make_dataset('virtual_ugi','train')
    train_ix=rng.choice(len(raw),size=n,replace=False)
    run('ugi_train',raw,ds,train_ix,{'random_groups':original})
    raw,ds=make_dataset('general','valid')
    if len(raw)//B<g: raise RuntimeError('Not enough General validation groups')
    gi=np.linspace(0,len(raw)//B-1,g,dtype=int)
    gen_ix=np.concatenate([np.arange(i*B,(i+1)*B) for i in gi])
    run('general_valid',raw,ds,gen_ix,{'original_groups':original,'shuffled_same_embeddings':perm})
    if a.shared_views:
        raw,ds=make_dataset('virtual_ugi','valid',shared=True)
        run('ugi_valid_shared',raw,ds,valid_ix,{'original_groups':original,'shuffled_same_embeddings':perm})
    report['complete']=True; save(); print('DONE:',a.output/'summary.json',flush=True)

if __name__=='__main__': main()
