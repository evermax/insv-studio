# Seam alignment tools (experimental)

Read back the per-sector seam offsets the GPU measures, via the data image
`INSV_ALIGN_DEBUG=2` renders (columns: sectors; rows: dβ, dφ, confidence,
reference ramp; ±4° full scale at the default step):

```bash
INSV_ALIGN_DEBUG=2 insv export clip.insv -r 180-240 --horizon level --fov 90 --width 1080 --no-enhance --no-music -o out
ffmpeg -i out/*.mp4 -vf scale=32:4:flags=area -f rawvideo -pix_fmt rgb24 data.rgb
python3 tools/seam/offsets.py data.rgb    # per-sector stability
python3 tools/seam/fitmodel.py data.rgb   # global model → INSV_ALIGN_MODEL=...
```

`INSV_ALIGN_MODEL` freezes the global seam model for a file (it drifts by a
few tenths of a degree between files, likely with temperature).
