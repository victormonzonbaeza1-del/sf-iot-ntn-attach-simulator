"""Bundle Protocol version 7 (RFC 9171) over the Licklider Transmission Protocol (LTP, RFC 5326) on the feeder link.
Bundles are encoded byte by byte to get their real size; LTP is simulated segment by segment."""
import numpy as np
def head(major,n):
    for k,(lim,size) in enumerate(((24,0),(1<<8,1),(1<<16,2),(1<<32,4),(1<<64,8))):
        if n<lim: return bytes([major<<5|(n if k==0 else 23+k)])+(n.to_bytes(size,"big") if size else b"")
def cbor(x):
    if isinstance(x,int): return head(0,x)
    if isinstance(x,bytes): return head(2,len(x))+x
    return head(4,len(x))+b"".join(map(cbor,x))
def eid(node,service): return [2,[node,service]]                  # ipn scheme
def primary(dst,src,rpt,ts,life,flags=0,crc=0):
    b=[7,flags,crc,dst,src,rpt,ts,life]; return cbor(b+([bytes(4 if crc==2 else 2)] if crc else []))
def block(kind,number,flags,data): return cbor([kind,number,flags,0,data])
def bcb(target,source):
    """Block Confidentiality Block with AES-256-GCM (RFC 9172, RFC 9173): 12-byte IV, scope flags, 16-byte tag, no wrapped key."""
    asb=[[target],2,1,source,[[1,bytes(12)],[2,3],[4,7]],[[[1,bytes(16)]]]]
    return block(12,2,1,b"".join(map(cbor,asb)))
def bundle(payload,secure=True):
    """Bytes of one bundle from the ground MME to a satellite: CRC-32C on the primary block, payload encrypted if secure. Lifetime 24 h."""
    p=primary(eid(10025,2),eid(10001,2),eid(10001,0),[851_000_000_000,1000],86_400_000,0,2)
    return b"\x9f"+p+(bcb(1,eid(10001,2)) if secure else b"")+block(1,1,0,bytes(payload))+b"\xff"
def sdnv(n): return max(1,-(-int(n).bit_length()//7))
def ltp_header(offset,length,checkpoint):
    h=1+sdnv(10001)+sdnv(1000)+1+1+sdnv(offset)+sdnv(length); return h+(sdnv(1000)+sdnv(1000) if checkpoint else 0)
def ltp(rng,size,loss,rate,seg,margin,rtt=.02):
    """One LTP red block. Returns (time until the receiver has it all, bytes sent up, bytes sent down by the satellite), in s and bytes.
    Data segments, checkpoints and reports are each lost with probability loss. A lost checkpoint or report costs a timeout."""
    off=np.arange(0,size,seg); ln=np.minimum(seg,size-off); got=np.zeros(len(off),bool); t=0.; up=0; down=0; done=None; todo=np.arange(len(off))
    while True:
        for k in todo:
            b=ln[k]+ltp_header(off[k],ln[k],k==todo[-1]); up+=b; t+=8*b/rate; ok=rng.random()>=loss
            if ok: got[k]=True
        if done is None and got.all(): done=t+rtt/2
        if ok:                                                    # the checkpoint arrived: the receiver reports what it has
            runs=int(got[0])+int((got[1:]&~got[:-1]).sum()); r=1+sdnv(10001)+2+1+2+2+sdnv(size)+1+1+runs*2*sdnv(size); down+=r; t+=rtt+8*r/rate
            if rng.random()>=loss:
                up+=1+sdnv(10001)+2+1+2                             # report acknowledgment
                if got.all(): return done,up,down
                todo=np.where(~got)[0]; continue
        t+=margin+rtt; todo=np.array([todo[-1]])                  # timeout: the checkpoint is sent again
class Transport:
    """How bundles cross the feeder link. kind: "ltp"; "retry" (all segments once per contact, repeated at the next contact if any is lost);
    "once" (all segments at one contact, never repeated)."""
    def __init__(s,kind,size,loss,P,seed=0,n=4000):
        B=P["bundle_protocol"]; r=P["feeder_rate_bit_s"]; s.kind,s.q=kind,P["feeder_success"]; g=np.random.default_rng(seed); m=-(-size//B["segment_bytes"]); s.nseg=m
        if kind=="ltp":
            x=np.array([ltp(g,size,loss,r,B["segment_bytes"],B["timeout_margin_s"]) for _ in range(n)]); s.pool=x[:,0]; s.up,s.down=x[:,1].mean(),x[:,2].mean(); s.p=1.
        else: s.p=(1-loss)**m; s.pool=np.full(1,8*size/r); s.up,s.down=float(size),0.
    def arrive(s,g,c,t0,retry=False):
        """Delivery times for data ready at times t0 over the contacts c (start, end); inf if never."""
        L=len(t0); out=np.full(L,np.inf); ready=t0.copy(); need=s.pool[g.integers(len(s.pool),size=L)]; active=np.isfinite(t0)
        for a,b in c:
            if not active.any(): break
            now=active&(b>ready); up=now&(g.random(L)<s.q); st=np.maximum(a,ready); room=b-st
            if s.kind=="ltp":
                fin=up&(need<=room); out[fin]=(st+need)[fin]; active&=~fin; part=up&~fin; need[part]-=room[part]; ready[part]=b
            else:
                fit=up&(need<=room); fin=fit&(g.random(L)<s.p); out[fin]=(st+need)[fin]; active&=~fin
                if s.kind=="once" and not retry: active&=~fit
        return out
def sample(r,g,L,ps,req,av):
    """Like Req.sample, with the request carried by transport req and the vectors by transport av."""
    G=req.arrive(g,r.fc[r.i],np.zeros(L),retry=True); R=np.stack([G if j==r.i else av.arrive(g,r.fc[j],G) for j in range(r.N)],1)
    ok=np.isfinite(G); c=r.fc[r.i]; now=ok&(g.random(L)<av.p); R[:,r.i]=np.where(now,G+av.pool.mean(),np.inf)      # satellite i: the contact is up, so the vectors follow the request
    if av.kind=="retry":                                             # lost there: repeat from the next contact on
        k=np.searchsorted(c[:,0],G,side="right"); end=np.r_[0.,c[:,1]][k]; m=ok&~now; R[m,r.i]=av.arrive(g,c,np.where(m,end,np.inf))[m]
    return R,G,g.random((L,len(r.tq)))<ps
