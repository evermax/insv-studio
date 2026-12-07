import sys, bisect, math
raw=open(sys.argv[1],'rb').read(); W,H=32,4; N=len(raw)//(W*H*3)
step=0.5; rng=8*step  # degrees for full ±0.5 swing
def px(f,x,y): return raw[(f*W*H+y*W+x)*3+1]  # green channel ~ gray
# ramp from row 3 (median over frames) → value
ramp=[sorted(px(f,x,3) for f in range(0,N,10))[len(range(0,N,10))//2] for x in range(W)]
vals=[(x+0.5)/W for x in range(W)]
def inv(p):
    if p<=ramp[0]: return vals[0]*p/max(ramp[0],1)
    for i in range(W-1):
        if ramp[i]<=p<=ramp[i+1]: return vals[i]+(vals[i+1]-vals[i])*(p-ramp[i])/max(ramp[i+1]-ramp[i],1)
    return 1.0
F=[[(  (inv(px(f,x,0))-0.5)*2*rng, (inv(px(f,x,1))-0.5)*2*rng, inv(px(f,x,2))) for x in range(W)] for f in range(N)]
print("frames",N,"ramp",ramp[:4],ramp[-4:])
print("sec  meanW  valid%  db_mean db_sd  dp_mean dp_sd  p95jump/frame  maxjump  bigjumps(>0.3deg)")
for x in range(W):
    w=[F[f][x][2] for f in range(N)]; db=[F[f][x][0] for f in range(N)]; dp=[F[f][x][1] for f in range(N)]
    j=sorted(math.hypot(db[f]-db[f-1],dp[f]-dp[f-1]) for f in range(1,N))
    m=lambda a:sum(a)/len(a); sd=lambda a:(sum((v-m(a))**2 for v in a)/len(a))**.5
    print(f"{x:3d} {m(w):5.2f} {100*sum(v>0.5 for v in w)/N:6.0f}  {m(db):6.2f} {sd(db):5.2f}  {m(dp):6.2f} {sd(dp):5.2f}  {j[int(.95*len(j))]:8.3f} {j[-1]:8.2f} {sum(v>0.3 for v in j):6d}")
# time series of the whole ring: average per-frame jump
tj=[sum(math.hypot(F[f][x][0]-F[f-1][x][0],F[f][x][1]-F[f-1][x][1]) for x in range(W))/W for f in range(1,N)]
print("mean ring jump per frame per second (deg):", " ".join(f"{sum(tj[s*30:(s+1)*30])/30:.3f}" for s in range(N//30)))
