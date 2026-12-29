"""Exploratory matched allocation cache and paired timing check."""
import gzip, hashlib, json, os, sys, time
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

sources={42:"f627652d-014f-4ccf-b339-3a54a1cf4e03",137:"0b811afc-c82b-443d-8a13-aec540dd158b",2027:"99a099ef-5202-4e90-9f68-791e572f119d"}
root=Path.home()/".local/share/openresearch/local-runs"
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
limits=np.linspace(.5,.95,10,dtype=np.float32)
grid=np.linspace(0,1,101)

def area(b):
    return (b[:,2:4]-b[:,:2]).clip(min=0).prod(axis=1)

def intersection(g,p):
    upper=np.minimum(g[:,None,2:4],p[None,:,2:4])
    lower=np.maximum(g[:,None,:2],p[None,:,:2])
    return (upper-lower).clip(min=0).prod(axis=2)

def match(raw,boxes):
    rows=np.array([list(map(float,x.split(",")[:6])) for x in raw.splitlines() if x.strip()],dtype=float).reshape(-1,6)
    rows[:,2:4]+=rows[:,:2]
    g=rows[(rows[:,4]==1)&(rows[:,5]>=1)&(rows[:,5]<=10)]
    ignore=rows[rows[:,4]==0]
    p=np.array(boxes,dtype=float).reshape(-1,6)
    assert np.isfinite(p).all() and (np.diff(p[:,4])<=0).all()
    ga,pa=area(g),area(p)
    inter=intersection(g,p)
    iou=inter/(ga[:,None]+pa-inter+1e-7)
    iou*=g[:,5,None]==p[None,:,5]+1
    masked=(intersection(ignore,p)/(pa+1e-7)>.5).any(axis=0)
    hits=np.zeros((len(p),10),dtype=bool)
    small=np.zeros_like(hits)
    for j,cut in enumerate(limits):
        r,c=np.nonzero(iou>=cut)
        idx=np.argsort(iou[r,c])[::-1]
        idx=idx[np.unique(c[idx],return_index=True)[1]]
        idx=idx[np.unique(r[idx],return_index=True)[1]]
        hits[c[idx],j]=True
        small[c[idx],j]=ga[r[idx]]<1024
    return p[:,4:6],hits,small,masked,pa<1024,g[:,5]-1,ga<1024

def compute(items):
    pred,tp,sm,mask,ps,c,gs=[np.concatenate(v) for v in zip(*items)]
    result={}
    for name,hits,keep,labels in [
        ("replay",tp,np.ones_like(tp),c),
        ("masked",tp,tp|~mask[:,None],c),
        ("small",sm,sm|(~tp&(~mask&ps)[:,None]),c[gs])]:
        matrix=[]
        for k in range(10):
            n=(labels==k).sum()
            assert n>0
            ix=np.flatnonzero(pred[:,1]==k)
            ix=ix[np.argsort(-pred[ix,0],kind="stable")]
            aps=[]
            for j in range(10):
                selected=ix[keep[ix,j]]
                count=hits[selected,j].cumsum()
                recall=count/n
                precision=count/np.arange(1,len(count)+1)
                envelope=np.maximum.accumulate(np.r_[1.,precision,0.,0.][::-1])[::-1]
                curve=np.interp(grid,np.r_[0.,recall,recall[-1] if len(count) else 1.,1.],envelope)
                aps.append(np.trapezoid(curve,grid) if count.size and count[-1] else 0.)
            matrix.append(aps)
        result[name]=float(np.mean(matrix))
        result[name+"50"]=float(np.mean(np.array(matrix)[:,0]))
    return result

def prepare(items):
    # Stable order: image name, then resolution (only one survives), then detector rank.
    pred,tp,sm,mask,ps,c,gs=[np.concatenate(v) for v in zip(*items)]
    source=np.repeat(np.arange(len(items),dtype=np.int16),[len(a[0]) for a in items])
    target=np.repeat(np.arange(len(items)),[len(a[5]) for a in items])
    packed=[]
    for k in range(10):
        idx=np.flatnonzero(pred[:,1]==k)
        idx=idx[np.argsort(-pred[idx,0],kind='stable')]
        for small in [False,True]:
            labels=(c==k)&gs if small else c==k
            count=np.bincount(target[labels],minlength=len(items))
            for j in range(10):
                if small:
                    ix=idx[sm[idx,j]|(~tp[idx,j]&~mask[idx]&ps[idx])]
                    hit=sm[ix,j]
                else:
                    ix=idx[tp[idx,j]|~mask[idx]]
                    hit=tp[ix,j]
                packed.append((source[ix],np.flatnonzero(hit),count,small))
    return packed

def evaluate(packed,chosen):
    total=[0.,0.]
    for source,pos,count,small in packed:
        n=count@chosen
        assert n>0
        take=chosen[source]
        positions=pos[take[pos]]
        if not len(positions):
            continue
        # Only true positives increase recall. A run of false positives between
        # them needs one additional knot at the same recall, with the next envelope.
        rank=np.cumsum(take,dtype=np.int32)[positions]
        hits=np.arange(1,len(rank)+1)
        env=np.maximum.accumulate((hits/rank)[::-1])[::-1]
        gap=np.diff(rank,prepend=0)>1
        rec=np.repeat(hits,2).astype(float)
        rec[::2]-=gap
        precision=np.repeat(env,2)
        curve=np.interp(grid,np.r_[0.,rec/n,len(rank)/n,1.],np.r_[1.,precision,0.,0.])
        total[int(small)]+=np.trapezoid(curve,grid)
    return np.array(total) # sum over 100 class/IoU cells gives AP points

def main():
    src=root/"c4602530-64ad-47db-919e-330750311300"/"repo"
    extra=root/"6f91b4d4-f0d4-4395-a121-4061af44d323"/"repo"
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,"cpu")
    print("[config] blocks of 10 in sorted prefix order,100 draws seed 722, thumbnail 32x18 grayscale MSE")
    truth=json.load(gzip.open(src/"truth.json.gz"))
    assert truth==json.load(gzip.open(extra/"truth.json.gz"))
    names=sorted(truth)
    plans=np.load(extra/"plans.npz")
    assert list(plans["names"])==names and len(names)==1610
    prefix=np.array([n.split("_")[0] for n in names])
    import subprocess,zipfile,io
    from urllib.request import Request,urlopen
    target=Path.cwd()/".pillow"
    subprocess.run(["uv","pip","install","--quiet","--python",sys.executable,"--target",str(target),"pillow==11.3.0"],check=True)
    sys.path.insert(0,str(target))
    from PIL import Image
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,Image.__version__,"cpu")
    run.step(1)
    run.phase("download",1,"archive")
    import tempfile,shutil
    url="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
    tmp=tempfile.TemporaryFile()
    # Sparse file retaining the original offsets of test-dev and ZIP directory.
    for lo,hi in [(0,311999999),(1943564983-4194304,1943564982)]:
        tmp.seek(lo)
        with urlopen(Request(url,headers={"Range":f"bytes={lo}-{hi}"}),timeout=180) as resp:
            assert resp.status==206 and resp.headers["Content-Range"]==f"bytes {lo}-{hi}/1943564983"
            shutil.copyfileobj(resp,tmp)
            assert tmp.tell()==hi+1
    z=zipfile.ZipFile(tmp)
    folder="VisDrone2019-DET-test-dev/"
    names=sorted(Path(n).name for n in z.namelist() if n.startswith(folder+"images/") and n.endswith(".jpg"))
    assert len(set(names))==len(names)==1610
    assert names==sorted(truth)==list(plans["names"])
    digest=hashlib.sha256()
    thumb=[]
    for n in names:
        b=z.read(folder+"images/"+n)
        digest.update(b)
        digest.update(truth[n].encode())
        with Image.open(io.BytesIO(b)) as im:
            thumb.append(np.array(im.convert("L").resize((32,18),Image.Resampling.BOX),float))
    tmp.close()
    assert digest.hexdigest()=="5ae1de7a8021cf49244e6072fc6ee51e2aa2f22ef12bce6d274a0a7a5cb663f6"
    thumb=np.stack(thumb)
    masks=[np.ones(len(names),bool),~np.isin(prefix,["9999938","9999952"])]
    rng=np.random.default_rng(722)
    sizes=np.tile(plans["fast"],(101,1))
    groups=[np.flatnonzero(prefix==g) for g in np.unique(prefix)]
    blocks=[i[j:j+10] for i in groups for j in range(0,len(i),10)]
    for ix in blocks:
        for row in sizes[1:]:
            row[ix]=rng.permutation(sizes[0,ix])
        assert (sizes[:,ix].sum(axis=1)==sizes[0,ix].sum()).all()
    def minority(i):
        return int(min((sizes[0,i]==896).sum(),(sizes[0,i]==640).sum()))
    stats=[]
    for mask in masks:
        selected=[i for i in blocks if mask[i[0]]]
        active=[i for i in selected if minority(i)]
        # Expected MSE between two distinct images drawn uniformly in the prefix.
        mse=np.zeros(len(names))
        for i in groups:
            if len(i)>1:
                mse[i]=2*thumb[i].var(axis=0,ddof=1).mean()
        def distances(ix):
            adj=np.concatenate([((np.diff(thumb[i],axis=0))**2).mean(axis=(1,2)) for i in ix])
            return [float(adj.mean()),float(np.mean(np.concatenate([mse[i[:-1]] for i in ix])))]
        info=dict(blocks=len(selected),mixed=len(active),eligible=sum(map(len,active)),
                  minority=sum(map(minority,active)),changed=float((sizes[1:,mask]!=sizes[0,mask]).sum(axis=1).mean()),
                  neighbor_vs_prefix=distances(selected),mixed_neighbor_vs_prefix=distances(active))
        print("[design]",info)
        stats.append(info)
    np.savez(out/"design.npz",names=names,sizes=sizes)
    (out/"design.json").write_text(json.dumps(stats))
    ref=json.loads((src/"policies.json").read_text())
    output=np.empty((3,2,101,2))
    run.step(1)
    run.phase("score",606,"comparisons")
    done=0
    for si,seed in enumerate(sources):
        cache={}
        for file in [src/f"pred-{seed}.jsonl.gz",extra/f"other-{seed}.jsonl.gz"]:
            seen=set()
            with gzip.open(file,"rt") as f:
                for line in f:
                    x=json.loads(line)
                    if x.get("policy")=="fixed":
                        continue
                    n=x["image"]
                    if "policy" in x:
                        assert x["policy"]=="fast" and x["ms"]>0
                        assert sizes[0,names.index(n)]==x["size"]
                    key=(n,x["size"])
                    assert n not in seen and key not in cache and x["size"] in (640,896)
                    seen.add(n)
                    cache[key]=match(truth[n],x["boxes"])
            assert seen==set(names)
        packed=prepare([cache[n,r] for n in names for r in (640,896)])
        for m,mask in enumerate(masks):
            for d,plan in enumerate(sizes):
                chosen=((plan[:,None]==[640,896])&mask[:,None]).ravel()
                scores=evaluate(packed,chosen)
                if d in (0,1,100):
                    original=compute([cache[n,r] for n,r,keep in zip(names,plan,mask) if keep])
                    np.testing.assert_allclose(scores,[100*original[k] for k in ("masked","small")],atol=1e-8,rtol=0)
                    if m==0 and d==0:
                        base=next(row for row in ref if row["seed"]==seed and row["policy"]=="fast")
                        np.testing.assert_allclose(scores,[100*base[k] for k in ("masked","small")],atol=1e-8,rtol=0)
                output[si,m,d]=scores
                done+=1
                if done%20==0 or done==606:
                    run.step(done)
            print("[subset]",seed,m,output[si,m,0],output[si,m,1:101].mean(axis=0))
        del cache,packed
        np.save(out/f"scores-{seed}.npy",output[si])
    run.phase("summary",1,"comparison")
    result={}
    for m,key in enumerate(["full","without_both"]):
        a=output[:,m].mean(axis=0)
        b=a[1:]
        result[key]=dict(fast=a[0].tolist(),mean=b.mean(axis=0).tolist(),
            delta=(a[0]-b.mean(axis=0)).tolist(),ge=(b>=a[0]).sum(axis=0).tolist(),
            spread=np.percentile(b,[2.5,97.5],axis=0).tolist())
    (out/"summary.json").write_text(json.dumps(result))
    run.step(1,full=result["full"]["delta"][0],reduced=result["without_both"]["delta"][0])
    print("[result]",json.dumps(result),time.monotonic()-start)
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
