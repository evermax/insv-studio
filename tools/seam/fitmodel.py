import sys, math
# Fit dβ, dφ (deg) = c0 + c1 cos az + c2 sin az to time-averaged per-sector offsets from a data image dump.
raw=open(sys.argv[1],'rb').read(); W,H=32,4; N=len(raw)//(W*H*3); rng=4.0
px=lambda f,x,y: raw[(f*W*H+y*W+x)*3+1]
ramp=[sorted(px(f,x,3) for f in range(0,N,10))[len(range(0,N,10))//2] for x in range(W)]
def inv(p):
    for i in range(W-1):
        if ramp[i]<=p<=ramp[i+1]: return (i+0.5+(p-ramp[i])/max(ramp[i+1]-ramp[i],1))/W
    return 0.5/W if p<ramp[0] else 1-0.5/W
start=N//6  # skip warm-up
avg=[[sum((inv(px(f,x,y))-0.5)*2*rng for f in range(start,N))/(N-start) for y in (0,1)] for x in range(W)]
def fit(vals):
    A=[[0]*3 for _ in range(3)]; b=[0]*3
    for x,v in enumerate(vals):
        az=2*math.pi*(x+0.5)/W; f=(1,math.cos(az),math.sin(az))
        for i in range(3):
            b[i]+=f[i]*v
            for j in range(3): A[i][j]+=f[i]*f[j]
    # gaussian elimination
    M=[A[i]+[b[i]] for i in range(3)]
    for i in range(3):
        for k in range(i+1,3):
            r=M[k][i]/M[i][i]; M[k]=[M[k][j]-r*M[i][j] for j in range(4)]
    c=[0]*3
    for i in (2,1,0): c[i]=(M[i][3]-sum(M[i][j]*c[j] for j in range(i+1,3)))/M[i][i]
    return c
a=fit([v[0] for v in avg]); bb=fit([v[1] for v in avg])
print("dbeta deg:", " ".join(f"{v:.3f}" for v in a), "| dphi deg:", " ".join(f"{v:.3f}" for v in bb))
print("ENV INSV_ALIGN_MODEL="+",".join(f"{v:.4f}" for v in a+bb))
