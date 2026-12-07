import sys, math
# Fine-resolution seam offset jitter from a 6-row data image (32x6 rgb24 frames).
raw=open(sys.argv[1],'rb').read(); W,H=32,6; N=len(raw)//(W*H*3); R=4.0
px=lambda f,x,y: raw[(f*W*H+y*W+x)*3+1]
ramp=[sorted(px(f,x,5) for f in range(0,N,10))[len(range(0,N,10))//2] for x in range(W)]
def inv(p):
    for i in range(W-1):
        if ramp[i]<=p<=ramp[i+1]: return (i+0.5+(p-ramp[i])/max(ramp[i+1]-ramp[i],1))/W
    return 0.5/W if p<ramp[0] else 1-0.5/W
def val(f,x,cr,fr):
    c=inv(px(f,x,cr)); fi=inv(px(f,x,fr))
    k=round(c*8-fi); v=(k+fi)/8
    return (v-0.5)*2*R
start=60
J=[]
for x in range(W):
    for f in range(start+1,N):
        J.append(math.hypot(val(f,x,0,2)-val(f-1,x,0,2), val(f,x,1,3)-val(f-1,x,1,3)))
J.sort(); n=len(J)
print(f"frame-to-frame change (deg): median {J[n//2]:.4f}  mean {sum(J)/n:.4f}  p95 {J[int(.95*n)]:.4f}  p99 {J[int(.99*n)]:.4f}")
