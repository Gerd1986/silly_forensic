"""MCP project lifecycle and bounded, non-destructive image folder inspection."""
from collections import Counter
from mcp.types import ToolAnnotations
from intensity import metadata
from tile_grid import parse_tile


def register(server, projects):
    reader=ToolAnnotations(readOnlyHint=True)
    writer=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False)

    @server.tool(annotations=writer)
    def create_project(name: str, parent: str = "", activate: bool = True) -> dict:
        """Create a fresh SQLite project in an allowed root; never overwrite any existing
        directory. Defaults to the first SILICONRE_PROJECT_ROOTS entry. Optionally activate.
        """
        return projects.create(name,parent,activate)

    @server.tool(annotations=writer)
    def open_project(path: str) -> dict:
        """Select an existing, schema-validated project under an allowed project root.
        Does not migrate or overwrite the database. In-flight tools retain their original target.
        """
        from analysis_jobs import recover
        opened = projects.open(path)
        recover(opened["project"])
        return opened

    @server.tool(annotations=reader)
    def get_active_project() -> dict:
        """Show active project, available layers and configured project/source roots.
        Works even without an existing project.
        """
        return dict(projects.describe(),server_version="1.18.0")

    @server.tool(annotations=reader)
    def list_projects(root: str = "", offset: int = 0, limit: int = 100) -> dict:
        """Page over immediate valid project folders under a configured root."""
        return projects.list_projects(root,offset,limit)

    @server.tool(annotations=reader)
    def inspect_image_folder(folder: str, offset: int = 0, limit: int = 100) -> dict:
        """Read a page of original image metadata in an allowed source directory.
        Counts all files and named grid coordinates, but bit-depth/shape summaries
        refer only to this page. Does not create projects, decode mosaics or edit originals.
        """
        if offset < 0 or not 1 <= limit <= 200:
            raise ValueError("Invalid metadata page (limit 1..200)")
        root,files=projects.source_files(folder)
        coords=Counter(parse_tile(f) for f in files)
        named=len(files)-coords.pop(None,0)
        page=[]
        for f in files[offset:offset+limit]:
            item=dict(name=f.name,tile=parse_tile(f),size_bytes=f.stat().st_size)
            try:
                item.update(metadata(f))
            except (ValueError,OSError,TypeError) as exc:
                item["error"]=str(exc)
            page.append(item)
        counts=Counter(str(p["bits"]) for p in page if "bits" in p)
        return dict(folder=str(root),total_files=len(files),named_grid_tiles=named,
                    duplicate_grid_positions=[list(k) for k,v in sorted(coords.items()) if v>1][:100],
                    duplicate_grid_position_count=sum(v>1 for v in coords.values()),
                    offset=offset,files=page,page_bit_depth_counts=dict(counts),
                    metadata_errors=sum("error" in p for p in page),
                    all_files_inspected=offset==0 and len(page)==len(files),
                    next_offset=offset+limit if offset+limit<len(files) else None)
