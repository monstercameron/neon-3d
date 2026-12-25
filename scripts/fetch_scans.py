#!/usr/bin/env python3
"""Download the photoscanned PBR materials used by build_shoothouse_v2.py (ambientCG, CC0 1.0: free to use and redistribute).
They land in assets/raw/scans/<id>/ (ignored by git); the packed result lives in assets/pistol_range.n3vt."""
import io, os, sys, urllib.request, zipfile
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "raw", "scans")
SCANS = {"Concrete036": "4K", "Concrete008": "4K", "Concrete031": "4K", "WoodSiding001": "4K", "Planks014": "4K", "Planks018": "4K", "Planks007": "4K", "Planks037A": "4K",
         "Planks012": "2K", "PaintedMetal002": "2K", "PaintedMetal004": "2K", "PaintedMetal006": "2K", "PaintedMetal007": "2K", "PaintedMetal008": "2K",
         "Metal021": "2K", "Metal037": "2K", "Metal054C": "2K", "Rust007": "2K", "Cardboard004": "2K", "Rubber004": "2K", "Fabric061": "2K", "CorrugatedSteel005": "2K"}
def fetch(name, res):
    d = os.path.join(DST, name)
    if os.path.isdir(d) and any(f.endswith("_Color.jpg") for f in os.listdir(d)): return
    raw = urllib.request.urlopen(urllib.request.Request(f"https://ambientcg.com/get?file={name}_{res}-JPG.zip", headers={"User-Agent": "neon3d-asset-fetch/1.0"}), timeout=120).read()
    os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for n in z.namelist():
            for m in ("Color", "NormalGL", "Roughness", "Displacement", "Metalness", "AmbientOcclusion"):
                if n.endswith(f"_{m}.jpg"): open(os.path.join(d, f"{name}_{m}.jpg"), "wb").write(z.read(n))
    print(name, res, len(raw) >> 20, "MiB", flush=True)
if __name__ == "__main__":
    for n in sys.argv[1:] or SCANS: fetch(n, SCANS.get(n, "2K"))
