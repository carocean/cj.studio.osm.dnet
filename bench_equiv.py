import sys,os,time,hashlib,numpy as np,pickle
D=os.path.abspath(sys.argv[1]);snapshot=os.path.abspath(sys.argv[2])
sys.path.insert(0,D);os.chdir(D);os.environ['DNET']='1'
import vis
with open(snapshot,'rb') as f:
    c=pickle.load(f)
n,S=c['net'],c['S'];nz=np.random.default_rng(11)
n.spikes=[];t0=time.time();vis.run(n,S,float(sys.argv[3]),nz,None);dt=time.time()-t0
sp=np.array(n.spikes);h=hashlib.md5(np.round(sp,6).tobytes()).hexdigest()
print(D,'用时',round(dt,2),'s 脉冲',len(sp),'hash',h,'wX和',repr(float(np.asarray(n.wX).sum())))
