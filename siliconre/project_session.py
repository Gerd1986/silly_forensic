"""Session-scoped project selection. Each MCP call pins one absolute project path.

Root checks govern new project/folder operations, not a filesystem sandbox.
Existing project databases must be trusted by the local operator.
"""
from contextlib import contextmanager, closing
from contextvars import ContextVar
from pathlib import Path
import json
import os
import re
import sqlite3
import threading
from uuid import uuid4

try:
    from .project_schema import ensure_project_schema
except ImportError:
    from project_schema import ensure_project_schema

_DB = "project.sqlite3"
_UNPINNED = object()
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1,10)),
             *(f"LPT{i}" for i in range(1,10))}


def _roots(value):
    return [Path(p).expanduser().resolve() for p in (value or "").split(os.pathsep) if p.strip()]


def _inside(path, roots):
    return any(path == r or path.is_relative_to(r) for r in roots)


def _unique(paths):
    return tuple(dict.fromkeys(paths))


def _valid_name(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[^<>:\"/\\|?*\x00-\x1f]{1,120}", name)
            or name in (".","..") or name != name.strip() or name.endswith(".")
            or name.split(".")[0].upper() in _RESERVED):
        raise ValueError("Provide a safe single project-folder name (1..120 characters)")
    return name


def project_database(path):
    path = Path(path).resolve()
    db = path / _DB
    if not db.is_file() or db.resolve().parent != path:
        raise ValueError("No project.sqlite3 in the selected directory")
    # Read-only validation does not create or migrate a project.
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True, timeout=5)) as cx:
        if not cx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='layers'").fetchone():
            raise ValueError("Not a SiliconRE project (layers table missing)")
        cols = {r[1] for r in cx.execute("PRAGMA table_info(layers)")}
        if not {"name","path"} <= cols:
            raise ValueError("Invalid SiliconRE layer schema")
    return db


class ProjectSession:
    def __init__(self, environ=None, *, desktop=False):
        self.desktop = desktop
        env = os.environ if environ is None else environ
        self._lock = threading.RLock()
        self._pin = ContextVar("siliconre_project", default=_UNPINNED)
        explicit = env.get("SILICONRE_PROJECT")
        initial = Path(explicit).expanduser().resolve() if explicit else Path.cwd().resolve()
        configured = _roots(env.get("SILICONRE_PROJECT_ROOTS"))
        default = (Path.home()/"Documents"/"SiliconRE").resolve()
        self.project_roots = _unique(configured or [default, *([initial.parent] if explicit else [])])
        self.default_root = self.project_roots[0]
        source_configured = _roots(env.get("SILICONRE_SOURCE_ROOTS"))
        self.source_roots = _unique(source_configured or
                                    [(Path.home()/"Downloads"/"bildlayer").resolve(),
                                     *self.project_roots, *([initial] if explicit else [])])
        # Respect an explicitly configured project even if outside a dedicated
        # default root, but never expand explicit root configuration.
        if not configured and initial.is_dir() and (initial/_DB).is_file():
            self.project_roots = _unique([*self.project_roots, initial])
            if not source_configured:
                self.source_roots = _unique([*self.source_roots, initial])
        self._active = None
        self._state_path = self.default_root/".siliconre_active_project.json" if not explicit and not desktop else None
        if _inside(initial,self.project_roots) and (initial/_DB).is_file():
            try:
                project_database(initial)
                self._active = initial
            except (ValueError, sqlite3.Error, OSError):
                pass
        if self._active is None and self._state_path and self._state_path.is_file():
            try:
                restored = self.resolve_project(json.loads(self._state_path.read_text(encoding="utf-8"))["project"])
                project_database(restored)
                self._active = restored
            except (ValueError, KeyError, TypeError, sqlite3.Error, OSError):
                pass

    @contextmanager
    def pin(self):
        # A concurrent open_project call cannot redirect an in-flight call.
        with self._lock:
            snapshot = self._active
        token = self._pin.set(snapshot)
        try:
            yield
        finally:
            self._pin.reset(token)

    def current(self):
        snapshot = self._pin.get()
        if snapshot is _UNPINNED:
            with self._lock:
                snapshot = self._active
        if snapshot is None:
            raise ValueError("No active SiliconRE project. Call create_project or open_project.")
        return snapshot

    def __fspath__(self):
        return os.fspath(self.current())

    def __truediv__(self, other):
        return self.current()/other

    def resolve_project(self, value):
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = self.default_root / p
        p = p.resolve()
        if not _inside(p,self.project_roots):
            raise ValueError("Project path is outside SILICONRE_PROJECT_ROOTS")
        return p

    def resolve_source(self, value):
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = self.source_roots[0]/p
        p = p.resolve()
        if not _inside(p,self.source_roots):
            raise ValueError("Image folder is outside SILICONRE_SOURCE_ROOTS")
        if not p.is_dir():
            raise ValueError(f"Image directory does not exist: {p}")
        return p

    def source_files(self, folder):
        try:
            from .batch_import import images_in_folder
        except ImportError:
            from batch_import import images_in_folder
        folder = self.resolve_source(folder)
        files = images_in_folder(folder, False)
        for f in files:
            if not f.resolve().is_relative_to(folder):
                raise ValueError("Image symlink points outside the selected folder")
        return folder, files

    def _activate(self, path):
        # Serialize the current-project pointer and optional restart state.
        with self._lock:
            if self._state_path:
                self.default_root.mkdir(parents=True,exist_ok=True)
                tmp = self.default_root/(f".active-{uuid4().hex}.tmp")
                try:
                    tmp.write_text(json.dumps({"project":str(path)}),encoding="utf-8")
                    tmp.replace(self._state_path)
                finally:
                    tmp.unlink(missing_ok=True)
            self._active = path

    def describe(self):
        with self._lock:
            active = self._active
        layers = None
        error = None
        if active:
            try:
                db = project_database(active)
                with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as cx:
                    layers = [r[0] for r in cx.execute("SELECT name FROM layers ORDER BY name")]
            except (ValueError, sqlite3.Error, OSError) as exc:
                error = str(exc)
        return dict(active=active is not None and error is None,
                    project=str(active) if active else None, layers=layers,
                    default_project_root=str(self.default_root),
                    allowed_project_roots=list(map(str,self.project_roots)),
                    allowed_source_roots=list(map(str,self.source_roots)),
                    error=error)

    def create(self,name,parent="",activate=True):
        name=_valid_name(name)
        parent=self.resolve_project(parent or str(self.default_root))
        # Creating a default root is allowed; arbitrary nested parent paths must
        # already exist, to prevent unexpectedly creating directory chains.
        if parent == self.default_root:
            parent.mkdir(parents=True,exist_ok=True)
        if not parent.is_dir():
            raise ValueError("Project parent directory does not exist")
        candidate=parent/name
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError("Project folder already exists; choose a fresh name")
        path=self.resolve_project(candidate)
        # Reject any existing folder, including existing empty folders/symlinks.
        path.mkdir(exist_ok=False)
        db=path/_DB
        owned=False
        try:
            with db.open("xb"):
                owned=True
            with closing(sqlite3.connect(str(db))) as cx:
                with cx:
                    ensure_project_schema(cx)
            project_database(path)
        except BaseException:
            if owned:
                db.unlink(missing_ok=True)
            try:
                path.rmdir()
            except OSError:
                pass
            raise
        if activate:
            self._activate(path)
        return dict(project=str(path),database=str(db),created=True,activated=activate,
                    layers=[])

    def open(self,path):
        p=self.resolve_project(path)
        project_database(p)
        self._activate(p)
        return self.describe()

    def list_projects(self,root="",offset=0,limit=100):
        if not 0 <= offset or not 1 <= limit <= 200:
            raise ValueError("Invalid project listing pagination")
        r=self.resolve_project(root or str(self.default_root))
        if not r.exists():
            return dict(root=str(r),projects=[],total=0,next_offset=None)
        if not r.is_dir():
            raise ValueError("Project root is not a directory")
        items=[]
        for p in sorted(r.iterdir(),key=lambda x:x.name.casefold()):
            if not p.is_dir() or p.is_symlink() or not (p/_DB).is_file():
                continue
            try:
                project_database(self.resolve_project(p))
            except (ValueError,sqlite3.Error,OSError):
                continue
            items.append(dict(name=p.name,path=str(p.resolve())))
        return dict(root=str(r),projects=items[offset:offset+limit],total=len(items),
                    next_offset=offset+limit if offset+limit<len(items) else None)
