"""Zhang-Suen thinning, crossing-number joints and deterministic local port matching."""
import numpy as np


def zhang_suen(binary):
    im=np.pad((binary>0).astype(np.uint8),1)
    while True:
        deleted=0
        for phase in (0,1):
            p=im[1:-1,1:-1]
            n=[im[:-2,1:-1],im[:-2,2:],im[1:-1,2:],im[2:,2:],
               im[2:,1:-1],im[2:,:-2],im[1:-1,:-2],im[:-2,:-2]]
            count=sum(n)
            transitions=sum(((n[k]==0)&(n[(k+1)%8]==1)).astype(np.uint8) for k in range(8))
            if phase==0:
                cond=(n[0]*n[2]*n[4]==0)&(n[2]*n[4]*n[6]==0)
            else:
                cond=(n[0]*n[2]*n[6]==0)&(n[0]*n[4]*n[6]==0)
            remove=(p==1)&(count>=2)&(count<=6)&(transitions==1)&cond
            deleted+=int(remove.sum());p[remove]=0
        if deleted==0: break
    return im[1:-1,1:-1]


def branch_count(sk):
    im=np.pad(sk.astype(np.uint8),1)
    n=[im[:-2,1:-1],im[:-2,2:],im[1:-1,2:],im[2:,2:],
       im[2:,1:-1],im[2:,:-2],im[1:-1,:-2],im[:-2,:-2]]
    return sum(((n[k]==0)&(n[(k+1)%8]>0)).astype(np.uint8) for k in range(8))*sk


def prune_spurs(sk,max_length=6):
    """Remove only short endpoint-to-junction twigs; preserve isolated short lines."""
    sk=sk.copy()
    for _ in range(2):
        counts=branch_count(sk)
        remove=[]
        for y,x in np.argwhere(counts==1):
            path=[(int(y),int(x))];seen=set(path)
            for step in range(max_length+1):
                y,x=path[-1]
                if len(path)>1 and counts[y,x]>=3:
                    if len(path)-1<=max_length:remove.extend(path[:-1])
                    break
                nexts=[]
                for dy in [-1,0,1]:
                    for dx in [-1,0,1]:
                        q=(y+dy,x+dx)
                        if q in seen or not (0<=q[0]<sk.shape[0] and 0<=q[1]<sk.shape[1]) or not sk[q]:continue
                        if dy and dx and (sk[y+dy,x] or sk[y,x+dx]):continue
                        nexts.append(q)
                if len(nexts)!=1:break
                path.append(nexts[0]);seen.add(nexts[0])
        if not remove:break
        for p in remove:sk[p]=0
    return sk


