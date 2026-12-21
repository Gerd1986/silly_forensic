"""Deterministic disk-backed SEM tile-grid BigTIFF writer."""
import json
import re
import shutil
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image
try:
    from .batch_import import EXTENSIONS
    from .grid_registration import register_grid
    from .intensity import read_native_roi
except ImportError:
    from batch_import import EXTENSIONS
    from grid_registration import register_grid
    from intensity import read_native_roi

PATTERN=re.compile(r"^tile_(\d+)-(\d+)(?:[-_.]|$)",re.IGNORECASE)

def parse_tile(path):
    match=PATTERN.match(Path(path).stem)
    return (int(match.group(1)),int(match.group(2))) if match else None

def tile_mode(path, im):
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tif:
            page=tif.pages[0]
            if page.bitspersample > 8:
                if page.dtype.kind=="u" and page.bitspersample==16 and page.samplesperpixel==1:
                    return "I;16"
                raise ValueError("High-depth grid stitching currently supports uint16 grayscale only")
    if im.mode in ("I;16","I;16B","I;16L") or (im.mode=="I" and im.format=="PNG"):
        return "I;16"
    if im.mode in ("I","F"):
        raise ValueError("Unsupported high-depth tile type")
    return "L" if im.mode in ("1","L") else "RGB"

def plan_tile_grid(paths,max_pixels=25_000_000_000):
    mapping={}
    dimensions=None
    mode=None
    for item in paths:
        path=Path(item).resolve()
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Invalid image: {path}")
        position=parse_tile(path)
        if position is None:
            raise ValueError(f"No Tile_ROW-COL coordinate in {path.name}")
        if position in mapping:
            raise ValueError(f"Duplicate tile coordinate {position}")
        with Image.open(path) as im:
            if dimensions is None:
                dimensions=im.size
                mode=tile_mode(path,im)
            elif im.size!=dimensions:
                raise ValueError(f"Different tile dimensions: {path.name}")
            elif (tile_mode(path,im)=="I;16") != (mode=="I;16"):
                raise ValueError("Do not mix 8-bit and 16-bit tiles in one mosaic")
        mapping[position]=path
    if not mapping:
        raise ValueError("No tiles selected")
    rows=[p[0] for p in mapping]
    cols=[p[1] for p in mapping]
    r0,r1=min(rows),max(rows)
    c0,c1=min(cols),max(cols)
    width=(c1-c0+1)*dimensions[0]
    height=(r1-r0+1)*dimensions[1]
    if width*height>max_pixels:
        raise ValueError(f"Grid {width}x{height} exceeds {max_pixels} pixels")
    missing=[(row,col) for row in range(r0,r1+1)
             for col in range(c0,c1+1) if (row,col) not in mapping]
    return {"tiles":mapping,"tile_size":dimensions,"mode":mode,
            "bounds":[r0,r1,c0,c1],"size":[width,height],"missing":missing}

def stitch_tile_grid(paths,output,max_pixels=25_000_000_000,align=True,overlap=None,progress=None):
    plan=plan_tile_grid(paths,max_pixels)
    r0,r1,c0,c1=plan["bounds"]
    tw,th=plan["tile_size"]
    positions={(row,col):((col-c0)*tw,(row-r0)*th)
               for row,col in plan["tiles"]}
    edges=[]
    if align:
        positions,edges=register_grid(plan["tiles"],(tw,th),overlap=overlap,
                        progress=(lambda done,total,message:progress(int(800*done/max(total,1)),1000,message))
                        if progress else None)
        plan["size"]=[max(x+tw for x,y in positions.values()),
                      max(y+th for x,y in positions.values())]
        if plan["size"][0]*plan["size"][1]>max_pixels:
            raise ValueError("Registered mosaic exceeds output pixel limit")
    write_grid_image(plan,positions,output,progress,800 if align else 0)
    result={"method":(("fei_stage_image_refined_bigtiff" if any(e.get("selection")=="image_refined" for e in edges)
                       else "fei_stage_metadata_bigtiff") if any(e.get("position_hint")=="fei_xml_34683" for e in edges)
                      else "overlap_tile_grid_bigtiff") if align else "filename_tile_grid_bigtiff",
            "review_required_edges":sum(bool(e.get("review_required")) for e in edges),
            "metadata_only_edges":sum(e.get("selection","").startswith("metadata_only") for e in edges),
            "overlap_policy":"later_row_column_source_wins",
            "output_bits":16 if plan["mode"]=="I;16" else 8,
            "registration_edges":edges,
            "requested_overlap_percent":list(overlap) if overlap is not None else None,
            "electrically_verified":False,
            "row_direction":"increasing_down","column_direction":"increasing_right",
            "bounds":plan["bounds"],"tile_size":list(plan["tile_size"]),
            "size":plan["size"],"missing_tiles":[list(rc) for rc in plan["missing"]],
            "sources":[{"row":row,"column":col,"path":str(path),
                        "position":list(positions[(row,col)])}
                       for (row,col),path in sorted(plan["tiles"].items())],
            "output":str(Path(output).resolve())}
    Path(output).resolve().with_suffix(".sources.json").write_text(
        json.dumps(result,indent=2),encoding="utf-8")
    return result


def write_grid_image(plan,positions,output,progress=None,progress_start=0):
    """Render integer or subpixel tile origins in bounded memory, in manifest order."""
    tw,th=plan["tile_size"]
    target=Path(output).resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.stem+".partial"+target.suffix)
    if target in plan["tiles"].values() or temp in plan["tiles"].values():
        raise ValueError("Output must not overwrite a source tile")
    channels=1 if plan["mode"] in ("L","I;16") else 3
    dtype=np.uint16 if plan["mode"]=="I;16" else np.uint8
    shape=(plan["size"][1],plan["size"][0]) if channels==1 else (
        plan["size"][1],plan["size"][0],3)
    output_bytes=int(np.prod(shape,dtype=np.int64))*np.dtype(dtype).itemsize
    if shutil.disk_usage(target.parent).free < output_bytes+100_000_000:
        raise ValueError(f"Not enough free disk space ({output_bytes/1e9:.2f} GB needed)")
    canvas=None
    try:
        canvas=tifffile.memmap(temp,shape=shape,dtype=dtype,bigtiff=True,
                              photometric="minisblack" if channels==1 else "rgb")
        # Fill by stripes to avoid allocating a giant temporary array.
        for y in range(0,shape[0],256):
            if progress:
                progress(progress_start,1000,"Initializing mosaic storage")
            canvas[y:min(y+256,shape[0])]=32768 if dtype==np.uint16 else 127
        for number,((row,col),path) in enumerate(sorted(plan["tiles"].items()),1):
            if dtype==np.uint16:
                tile,_=read_native_roi(path,(0,0,tw,th),max_pixels=24_000_000)
            else:
                with Image.open(path) as im:
                    tile=np.asarray(im.convert(plan["mode"]))
            fx,fy=positions[(row,col)]
            x,y=round(fx),round(fy)
            if abs(fx-x)>1e-6 or abs(fy-y)>1e-6:
                import cv2
                shift=np.float64([[1,0,fx-x],[0,1,fy-y]])
                tile=cv2.warpAffine(tile,shift,(tw,th),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            canvas[y:y+th,x:x+tw]=tile
            if progress:
                base=progress_start
                progress(base+int((1000-base)*number/len(plan["tiles"])),1000,
                         f"Writing tile {number}")
        canvas.flush()
        # Explicitly close the underlying Windows mmap before renaming.
        canvas._mmap.close()
        canvas=None
        temp.replace(target)
    finally:
        if canvas is not None:
            canvas._mmap.close()
            canvas=None
        if temp.exists():
            temp.unlink()