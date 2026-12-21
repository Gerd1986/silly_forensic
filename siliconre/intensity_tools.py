"""MCP tools for bounded, native-depth image measurements."""
from mcp.types import ToolAnnotations
from image_regions import layer_path
from intensity import metadata, read_native_roi, statistics, histogram, profile, window
import analysis_store as research


def register(server, project, visual_connect, connect, image_result):
    read_only = ToolAnnotations(readOnlyHint=True)

    def path_for(layer):
        with visual_connect() as db:
            return layer_path(db, project, layer)

    def read(layer, x, y, width, height):
        a, info = read_native_roi(path_for(layer), (x, y, width, height))
        return a, dict(layer=layer, source=info, roi=[x,y,width,height],
                       coordinate_frame=layer, coordinates="native pixel indices; X right, Y down")

    @server.tool(annotations=read_only)
    def get_image_metadata(layer: str) -> dict:
        """Get source bit depth, dimensions, channel count and measurement convention."""
        return dict(layer=layer, **metadata(path_for(layer)))

    @server.tool(annotations=read_only)
    def get_pixel_values(layer: str, x: int, y: int, width: int = 1, height: int = 1) -> dict:
        """Exact unwindowed grayscale ROI values, row-major, maximum 4096 pixels."""
        if width*height > 4096:
            raise ValueError("Request at most 4096 pixels")
        a, meta = read(layer,x,y,width,height)
        return dict(meta, values=a.tolist())

    @server.tool(annotations=read_only)
    def get_region_statistics(layer: str, x: int, y: int, width: int, height: int) -> dict:
        """Native grayscale statistics and percentiles; at most 4 million source pixels."""
        a, meta = read(layer,x,y,width,height)
        return dict(meta, statistics=statistics(a))

    @server.tool(annotations=read_only)
    def get_histogram(layer: str, x: int, y: int, width: int, height: int,
                      bins: int = 256, start_bin: int = 0, limit: int = 1024) -> dict:
        """Native ROI histogram. Use bins=65536 for exact uint16 counts, page with start_bin.
        Each bin covers bin_width consecutive integer values, starting at index*bin_width.
        """
        a, meta = read(layer,x,y,width,height)
        counts, step = histogram(a,bins)
        if not 0 <= start_bin < bins or not 1 <= limit <= 1024:
            raise ValueError("Invalid histogram page")
        stop = min(bins, start_bin+limit)
        return dict(meta, bins=bins, bin_width=step, start_bin=start_bin,
                    counts=counts[start_bin:stop].tolist(), count_total=int(a.size),
                    next_bin=stop if stop < bins else None)

    @server.tool(annotations=read_only)
    def get_intensity_profile(layer: str, x1: int, y1: int, x2: int, y2: int,
                              samples: int = 0) -> dict:
        """Native intensity along a line (nearest pixel, up to 4096 samples).
        Endpoints use original layer coordinates; bounding rectangle must fit the ROI limit.
        """
        x,y=min(x1,x2),min(y1,y2)
        a, meta = read(layer,x,y,abs(x2-x1)+1,abs(y2-y1)+1)
        p = profile(a, (x1-x,y1-y), (x2-x,y2-y), samples)
        p["x"] = [v+x for v in p["x"]]
        p["y"] = [v+y for v in p["y"]]
        return dict(meta, profile=p)

    @server.tool(annotations=read_only)
    def compare_regions(layer: str, first: list[int], second: list[int]) -> dict:
        """Compare two native-intensity ROIs [x,y,w,h] on one layer. Not a material ID."""
        a, ma = read(layer,*first); b, mb = read(layer,*second)
        sa,sb=statistics(a),statistics(b)
        return dict(first=dict(ma,statistics=sa),second=dict(mb,statistics=sb),
                    mean_difference=sb["mean"]-sa["mean"],
                    note="Intensity contrast alone does not establish material or doping.")

    @server.tool(annotations=read_only)
    def get_processed_image(layer: str, x: int, y: int, width: int, height: int,
                            black: float | None = None, white: float | None = None,
                            gamma: float = 1., auto: bool = False,
                            clahe_clip: float = 0., false_color: bool = False):
        """Non-destructive native-depth window, gamma and optional CLAHE/false-color PNG.
        ROI max 1536 per side, no resampling; auto selects p1/p99. Numeric data stay native.
        Settings apply to this request only; never change project or source files.
        """
        if max(width,height) > 1536:
            raise ValueError("Display ROI supports at most 1536 pixels per side")
        a, meta = read(layer,x,y,width,height)
        display, settings = window(a,black,white,gamma,auto,clahe_clip,false_color)
        return image_result(dict(meta, display=settings, statistics=statistics(a)),
                            [(layer+" intensity preview",display,None)])

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                            idempotentHint=False))
    def save_intensity_candidate(layer: str, points: list[list[float]], structure: str,
                                  note: str = "", display_settings: dict | None = None) -> dict:
        """WRITE a separately reviewable polygon candidate (well/active/gate/contrast).
        Pixel coordinates are original layer coordinates. No inferred doping or connectivity.
        """
        if structure not in ("well", "active", "gate", "contrast"):
            raise ValueError("structure must be well, active, gate or contrast")
        info=metadata(path_for(layer))
        if not all(len(p)==2 and 0<=p[0]<info["width"] and 0<=p[1]<info["height"] for p in points):
            raise ValueError("Candidate point outside source")
        with connect() as db:
            return research.save_evidence(db,"region",[dict(layer=layer,points=points)],
                label=structure+" candidate",note=note,
                provenance=dict(method="native_intensity_review",structure=structure,
                                display_settings=display_settings or {}, source_bits=info["bits"]))
