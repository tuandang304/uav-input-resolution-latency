"""Streaming AP by load for the supplement: moved boxes, 448x768 available to the policy."""
import sys,json; import stream; from stream import *
stream.IN=IN[:0]+["s768","s896","s960","s1024","s1152","640"]; globals()["IN"]=stream.IN
seed=int(sys.argv[1]); d=Data(seed)
P={"f"+p:("latest",(p,),0) for p in ("s768","s896","s960","s1024","s1152")}
P["three"]=("slack",("s896","s960","s1152"),1); P["five"]=("slack",("s768","s896","s960","s1024","s1152"),1)
for ld in (("flat",1.),("slow",3.),("slow",3.5),("slow",5.)):
    print(json.dumps(dict(seed=seed,load=ld,**{k:evaluate(d,p,ld,1)[:2] for k,p in P.items()})),flush=True)
