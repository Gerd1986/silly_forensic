"""Draft connectivity over islands. Only reviewed or proposed edges conduct."""

from collections import Counter, defaultdict, deque

import net_models as logic


def solve(base, history=None, reviewed_only=False):
    reviews = {r["link_id"]: r for r in (history or [])}
    components = base["components"]
    parent = {k: k for k in components}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    links = []
    for raw in base["links"]:
        decision = reviews.get(raw["id"])
        state = (
            decision["decision"] if decision and decision["decision"] != "reset" else raw["initial"]
        )
        enabled = state == "accepted" or (state == "proposed" and not reviewed_only)
        link = dict(raw, state=state, enabled=enabled, review=decision)
        links.append(link)
        if enabled:
            a, b = map(root, raw["ends"])
            parent[max(a, b)] = min(a, b)
    nets = {}
    tags = {}
    for k, node in components.items():
        name = "N_" + root(k).replace(".", "_")
        tags[k] = name
        group = nets.setdefault(
            name,
            dict(id=name, components=[], layers=[], links=[], pins=[], border=False, open_sites=[]),
        )
        group["components"].append(k)
        if node["layer"] not in group["layers"]:
            group["layers"].append(node["layer"])
        group["border"] |= node["border"]
    for link in links:
        if link["enabled"]:
            nets[tags[link["ends"][0]]]["links"].append(link["id"])
        elif link["state"] in ("open", "blocked"):
            for name in {tags[k] for k in link["ends"] if k}:
                nets[name]["open_sites"].append(link["id"])
    devices = []
    warnings = list(base["warnings"])
    unassigned = []
    for dev in base["devices"]:
        ports = {}
        for pin, d in dev["terminals"].items():
            key = dev["id"] + "." + pin
            name = tags.get(d["component"])
            ports[pin] = name
            if name:
                nets[name]["pins"].append(key)
                tags[key] = name
            else:
                unassigned.append(key)
        if ports["A"] and ports["A"] == ports["B"]:
            warnings.append(dev["id"] + " has both diffusion banks on the same net")
        devices.append(dict(dev, pins=ports))
    if unassigned:
        warnings.append(f"{len(unassigned)} terminals have no conductor assignment")
    ordered = sorted(nets.values(), key=lambda g: (-len(g["layers"]), -len(g["pins"]), g["id"]))
    counts = Counter(p["state"] for p in links)
    summary = dict(
        nets=len(nets),
        components=len(components),
        multilayer=sum(len(g["layers"]) > 1 for g in ordered),
        links=len(links),
        enabled=sum(p["enabled"] for p in links),
        states=dict(counts),
        devices=len(devices),
        unassigned_pins=len(unassigned),
        border_nets=sum(n["border"] for n in ordered),
    )
    return dict(
        nets=ordered,
        links=links,
        devices=devices,
        summary=summary,
        unassigned=unassigned,
        warnings=warnings,
        assignments=tags,
        reviewed_only=reviewed_only,
        electrically_verified=False,
    )


def route(data, source, target):
    """Minimum number of inter-layer transitions, with evidence for each step."""
    pinmap = {
        d["id"] + "." + k: p["component"]
        for d in data["devices"]
        for k, p in d["terminals"].items()
    }
    a, b = [pinmap.get(k, k) for k in (source, target)]
    if not a or not b or a not in data["components"] or b not in data["components"]:
        raise ValueError("Select two mapped terminals or conductor IDs")
    graph = defaultdict(list)
    for link in data["links"]:
        if link["enabled"]:
            u, v = link["ends"]
            graph[u].append((v, link))
            graph[v].append((u, link))
    previous = {a: None}
    todo = deque([a])
    while todo and b not in previous:
        u = todo.popleft()
        for v, edge in graph[u]:
            if v not in previous:
                todo.append(v)
                previous[v] = (u, edge)
    result = dict(
        source=source,
        target=target,
        connected=b in previous,
        steps=[],
        components=[],
        net_id=None,
        job_id=data["job_id"],
        revision=data["revision"],
        reviewed_only=data["reviewed_only"],
        electrically_verified=False,
    )
    if b in previous:
        result["net_id"] = data["assignments"][a]
        cur = b
        result["components"].append(cur)
        while cur != a:
            u, edge = previous[cur]
            result["steps"].append(
                dict(
                    start=u,
                    end=cur,
                    link_id=edge["id"],
                    xy=edge["xy"],
                    state=edge["state"],
                    method=edge["evidence"]["kind"],
                    pair=edge["pair"],
                )
            )
            result["components"].append(u)
            cur = u
        result["steps"].reverse()
        result["components"].reverse()
    return result


def study(data):
    """Represent via choices as revisioned questions in the existing A/B editor."""
    nodes = {
        k: dict(n, layer=data["reference"], physical_layer=n["layer"], priority=1)
        for k, n in data["components"].items()
    }
    base = dict(
        source="multilayer",
        layer=data["reference"],
        roi=data["roi"],
        job_id=data["job_id"],
        index=0,
        network_revision=data["revision"],
        stack_revision=data["stack_revision"],
        nodes=nodes,
        devices={},
        questions=[],
        observations=[],
        warnings=data["warnings"],
        fixed_links=[],
    )
    for d in data["devices"]:
        key = d["id"]
        ports = {}
        for pin, p in d["terminals"].items():
            name = key + "." + pin
            ports[pin] = name
            nodes[name] = dict(
                kind="gate" if pin == "G" else "bank", xy=p["xy"], layer=data["reference"]
            )
            if p["component"]:
                base["fixed_links"].append([name, p["component"]])
        base["devices"][key] = dict(
            ports=ports, box=d["box"], active_id=d["active_id"], review=d["review"]
        )
        logic.question(
            base,
            "type",
            [ports["G"]],
            note="Verify well and substrate independently",
            generated=True,
        )["device"] = key
    if not nodes or len(nodes) > logic.MAX_NODES:
        raise ValueError("Choose a region with 1..8192 terminals")
    groups = defaultdict(list)
    for edge in data["links"]:
        if edge["state"] in ("proposed", "accepted", "open"):
            groups[tuple(edge["ends"])].append(edge)
    for ends, items in groups.items():
        p = next((v for v in items if v["enabled"]), items[0])
        q = logic.question(
            base,
            "link",
            list(ends),
            point=p["xy"],
            layer=data["reference"],
            generated=True,
            note=" / ".join(p["pair"])
            + " · "
            + p["id"]
            + " · "
            + p["evidence"]["kind"]
            + " · "
            + p["state"],
        )
        q.update(join_initial=p["enabled"], link_ids=[v["id"] for v in items])
    return base
