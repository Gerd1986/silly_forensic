"""Conservative, zero-delay, bidirectional MOS switch simulation.

A run has no implicit voltage sources, storage capacitance, or inferred device
types. Only a preceding solved state can seed feedback between successive steps.
"""

from collections import defaultdict
from copy import deepcopy
from itertools import product
import math
import re

LEVELS = ("0", "1", "X", "Z")
DRIVES = (*LEVELS, "pull0", "pull1", "clock", "clock_n")
KINDS = ("nmos", "pmos", "unknown")
MAX_NETS = 8192
MAX_DEVICES = 2048
MAX_STEPS = 256
MAX_PROBES = 64
MAX_WORK = 8_000_000
ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")


def identifiers(values, valid, limit, field):
    if (
        not isinstance(values, list)
        or len(values) > limit
        or not all(isinstance(k, str) and k in valid for k in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{field} must contain up to {limit} distinct known IDs")
    return values


def check_pins(pins):
    if (
        not isinstance(pins, dict)
        or set(pins) != set("GAB")
        or not all(isinstance(k, str) and ID.fullmatch(k) for k in pins.values())
    ):
        raise ValueError(
            "Use G, A and B with nonempty net IDs (letters, digits, dot, dash or underscore)"
        )


def settings():
    return dict(
        drives={}, inputs=[], probes=[], names={}, types={}, positions={}, disabled=[], edits={}
    )


def prepare(base, options):
    """Apply sandbox changes to a separate circuit, retaining all original evidence."""
    defaults = settings()
    if not isinstance(options, dict) or set(options) - set(defaults):
        raise ValueError("Unknown circuit settings")
    opt = dict(defaults, **options)
    for k in ("drives", "names", "types", "positions", "edits"):
        if not isinstance(opt[k], dict):
            raise ValueError(k + " must be an object")
    nets = dict(base["nets"])
    devices = dict(base["devices"])
    for key, d in opt["edits"].items():
        if (
            not isinstance(key, str)
            or not ID.fullmatch(key)
            or not isinstance(d, dict)
            or set(d) != {"kind", "pins"}
            or d["kind"] not in KINDS
        ):
            raise ValueError("Enter a switch ID, kind and pins")
        check_pins(d["pins"])
        devices[key] = dict(devices.get(key, {}), **d, edited=True)
        for n in d["pins"].values():
            nets.setdefault(n, dict(terminals=[], locations=[], added=True))
    if not nets or len(nets) > MAX_NETS or len(devices) > MAX_DEVICES:
        raise ValueError("Use a circuit with 1..8192 nets and up to 2048 switches")
    identifiers(opt["disabled"], devices, MAX_DEVICES, "Disabled switches")
    identifiers(opt["inputs"], nets, 8, "Truth table inputs")
    identifiers(opt["probes"], nets, MAX_PROBES, "Probes")
    for k, v in opt["drives"].items():
        if k not in nets or v not in DRIVES:
            raise ValueError(
                "Choose known net IDs and drives 0, 1, X, Z, pull0, pull1, clock or clock_n"
            )
    for k, v in opt["names"].items():
        if (
            k not in nets
            or not isinstance(v, str)
            or not v.strip()
            or len(v) > 48
            or not v.isprintable()
        ):
            raise ValueError("Choose a known net and a printable label up to 48 characters")
    labels = [opt["names"].get(k, k).strip().casefold() for k in nets]
    if len(set(labels)) != len(labels):
        raise ValueError("Net labels must be unique")
    for k, v in opt["types"].items():
        if k not in devices or v not in KINDS:
            raise ValueError("Choose a known switch and nmos, pmos or unknown")
    for k, xy in opt["positions"].items():
        if (
            k not in devices
            or not isinstance(xy, list)
            or len(xy) != 2
            or not all(
                type(v) in (float, int) and math.isfinite(v) and abs(v) <= 100000 for v in xy
            )
        ):
            raise ValueError("Invalid schematic position")
    disabled = set(opt["disabled"])
    for k, d in devices.items():
        check_pins(d["pins"])
        if any(n not in nets for n in d["pins"].values()) or d["kind"] not in KINDS:
            raise ValueError("Invalid pin or kind on " + k)
        devices[k] = dict(d, kind=opt["types"].get(k, d["kind"]), disabled=k in disabled)
    return dict(nets=nets, devices=devices, settings=opt)


def update(base, options, changes):
    """Maps are patched per key (null removes a key), lists are replaced."""
    if not isinstance(changes, dict) or set(changes) - set(settings()):
        raise ValueError("Unknown circuit setting")
    opts = deepcopy(options)
    for key, value in changes.items():
        if isinstance(opts[key], dict):
            if not isinstance(value, dict):
                raise ValueError("Use a mapping for " + key)
            for k, v in value.items():
                if v is None:
                    opts[key].pop(k, None)
                else:
                    opts[key][k] = v
        else:
            opts[key] = deepcopy(value)
    prepare(base, opts)
    return opts


def mode(kind, level):
    if kind == "unknown" or level not in ("0", "1"):
        return "maybe"
    return "on" if (kind == "nmos") == (level == "1") else "off"


class Groups:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, k):
        p = self.parent
        while p[k] != k:
            p[k] = p[p[k]]
            k = p[k]
        return k

    def join(self, a, b):
        u, v = self.root(a), self.root(b)
        if u != v:
            self.parent[max(u, v)] = min(u, v)


def resolved(strong, weak):
    if strong:
        return "0" if strong == 1 else "1" if strong == 2 else "X"
    return ("Z", "0", "1", "X")[weak]


class Engine:
    """Hard connections form islands. Conditional paths bound possible drives."""

    def __init__(self, circuit):
        self.nets = list(circuit["nets"])
        self.index = {k: i for i, k in enumerate(self.nets)}
        self.n = len(self.nets)
        self.switches = [
            (key, d["kind"], *(self.index[d["pins"][p]] for p in "GAB"))
            for key, d in circuit["devices"].items()
            if not d["disabled"]
        ]
        self.work = 0

    def network(self, state, drives):
        n = self.n
        self.work += n + len(self.switches)
        if self.work > MAX_WORK:
            raise ValueError(
                "Simulation budget reached. Reduce the region, step count or input count."
            )
        hard = Groups(n)
        maybe = []
        modes = {}
        for key, kind, g, a, b in self.switches:
            switch = mode(kind, state[g])
            modes[key] = switch
            if switch == "on":
                hard.join(a, b)
            elif switch == "maybe":
                maybe.append((a, b))
        roots = [hard.root(i) for i in range(n)]
        strong = [0] * n
        weak = [0] * n
        for i, v in drives.items():
            r = roots[i]
            if v in ("pull0", "pull1"):
                weak[r] |= 1 if v == "pull0" else 2
            elif v != "Z":
                strong[r] |= {"0": 1, "1": 2, "X": 4}[v]

        # A definitely driven island terminates a conditional path. Otherwise an
        # undetermined gate on a shared supply can poison every unrelated output.
        possible = Groups(n)
        for a, b in maybe:
            if not (strong[roots[a]] or strong[roots[b]]):
                possible.join(roots[a], roots[b])
        all_strong = strong.copy()
        all_weak = [0] * n
        for r in range(n):
            if not strong[r]:
                all_weak[possible.root(r)] |= weak[r]
        for a, b in maybe:
            u, v = roots[a], roots[b]
            if not strong[u]:
                all_strong[possible.root(u)] |= strong[v]
            if not strong[v]:
                all_strong[possible.root(v)] |= strong[u]
        exposed = defaultdict(int)
        for a, b in maybe:
            for i, j in ((a, b), (b, a)):
                if strong[roots[i]]:
                    exposed[i] |= all_strong[possible.root(roots[j])]
        result = []
        conflicts = []
        risks = []
        uncertain = []
        for i, r in enumerate(roots):
            u = possible.root(r)
            s, w = strong[r], weak[r]
            ps, pw = all_strong[u] | exposed.get(i, 0), all_weak[u]
            value = resolved(s, w)
            if (s & 3) == 3 or (not s and w == 3):
                conflicts.append(i)
            elif (ps & 3) == 3 or (not ps and pw == 3):
                risks.append(i)
            # Do not let a *possible* short turn an explicit supply into
            # an unknown gate drive. Report the risk separately. A real short
            # makes the entire conducting component indeterminate.
            if not s:
                if (value == "Z" and (ps or pw)) or (value in ("0", "1") and (ps | pw) & ~w):
                    uncertain.append(i)
                    value = "X"
            elif i not in drives or drives[i] in ("Z", "pull0", "pull1"):
                if value in ("0", "1") and ps & ~s:
                    uncertain.append(i)
                    value = "X"
            result.append(value)
        return tuple(result), modes, conflicts, risks, uncertain

    def settle(self, drive, seed=None, limit=96):
        numeric = {self.index[k]: v for k, v in drive.items() if v != "Z"}
        state = list(seed or ("Z",) * self.n)
        for i, v in numeric.items():
            if v in ("0", "1", "X"):
                state[i] = v
        state = tuple(state)
        states = [state]
        seen = {state: 0}
        status = "limit"
        unstable = []
        for it in range(1, limit + 1):
            values, modes, conflicts, risks, uncertain = self.network(state, numeric)
            if values == state:
                status = "stable"
                break
            if values in seen:
                status = "cycle"
                loop = states[seen[values] :]
                unstable = [i for i in range(self.n) if any(s[i] != values[i] for s in loop)]
                break
            seen[values] = it
            states.append(values)
            state = values
        if status != "stable":
            if status == "limit":
                # A partially propagated front can still affect downstream nets.
                unstable = [i for i in range(self.n) if numeric.get(i) not in ("0", "1")]
            # Do not expose an arbitrary cycle phase as a solved output.
            unknown = set(unstable)
            values = tuple("X" if i in unknown else v for i, v in enumerate(values))
            _, modes, conflicts, risks, uncertain = self.network(values, numeric)

        def names(indices):
            return [self.nets[i] for i in indices]

        return dict(
            status=status,
            iterations=it,
            values=dict(zip(self.nets, values)),
            switches=modes,
            conflicts=names(conflicts),
            possible_conflicts=names(risks),
            uncertain=names(uncertain),
            unstable=names(unstable),
            floating=names(i for i, v in enumerate(values) if v == "Z"),
            unknown=names(i for i, v in enumerate(values) if v == "X"),
        )


def drive_at(drives, tick):
    return {
        k: str((tick % 2) ^ int(v == "clock_n")) if v in ("clock", "clock_n") else v
        for k, v in drives.items()
    }


def simulate(
    circuit, steps=1, vectors=None, truth_inputs=None, initial=None, limit=96, start_tick=0
):
    """Independent rows for truth tables. Sequence vectors patch the preceding drives."""
    nets = circuit["nets"]
    if (
        type(limit) != int
        or not 1 <= limit <= 128
        or type(steps) != int
        or not 1 <= steps <= MAX_STEPS
    ):
        raise ValueError("Use 1..256 steps and 1..128 settling rounds")
    if type(start_tick) != int or not 0 <= start_tick <= 1_000_000_000:
        raise ValueError("Invalid starting tick")
    if initial is not None and (
        not isinstance(initial, dict)
        or any(k not in nets or v not in LEVELS for k, v in initial.items())
    ):
        raise ValueError("Feedback seed requires known nets and levels 0, 1, X or Z")
    table = truth_inputs is not None
    if table:
        identifiers(truth_inputs, nets, 8, "Truth table inputs")
        if not truth_inputs or vectors is not None or initial or steps != 1 or start_tick:
            raise ValueError("Use 1..8 truth inputs with no sequence, start tick or feedback seed")
        vectors = [dict(zip(truth_inputs, row)) for row in product("01", repeat=len(truth_inputs))]
    elif vectors is not None:
        if not isinstance(vectors, list) or not 1 <= len(vectors) <= MAX_STEPS or steps != 1:
            raise ValueError("Supply 1..256 vectors instead of a step count")
    else:
        vectors = [{}] * steps
    if len(vectors) * (len(nets) + len(circuit["devices"])) > 400000:
        raise ValueError("Use fewer vectors or a smaller region")
    engine = Engine(circuit)
    seed = tuple((initial or {}).get(k, "Z") for k in nets)
    drives = dict(circuit["settings"]["drives"])
    frames = []
    for i, changes in enumerate(vectors):
        if not isinstance(changes, dict) or any(
            k not in nets or v not in DRIVES for k, v in changes.items()
        ):
            raise ValueError("Invalid vector. Supply known net IDs and valid drives.")
        drives.update(changes)
        tick = 0 if table else i + start_tick
        effective = drive_at(drives, tick)
        result = engine.settle(effective, None if table else seed, limit)
        frames.append(dict(result, tick=tick, step=i, drives=effective, truth=table))
        seed = tuple(result["values"].values())
    return frames
