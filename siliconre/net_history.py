"""Persistent identities for the operator's accepted trace/via graph.

A member has an incarnation, so deleting and reusing a SQLite rowid never
resurrects its old ID. A merged net keeps the oldest anchor. Absorbed IDs
are retained for subsequent splits. Versions only record membership changes.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json


def ensure(db):
    db.execute("""CREATE TABLE IF NOT EXISTS net_members (
        token INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, ref INTEGER, layer TEXT,
        UNIQUE(kind,ref,layer))""")
    db.execute("""CREATE TABLE IF NOT EXISTS net_roots (
        serial INTEGER PRIMARY KEY AUTOINCREMENT, anchor INTEGER, rev INTEGER DEFAULT 0,
        body TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS net_versions (
        serial INTEGER, rev INTEGER, body TEXT, PRIMARY KEY(serial,rev))""")
    for kind in ("trace", "via"):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS forget_{kind}_incarnation
            AFTER DELETE ON {kind}_candidates BEGIN
              DELETE FROM net_members WHERE kind='{kind}' AND ref=OLD.id;
            END""")


def name(serial):
    return f"net_{serial:04d}"


def history(db, net_id="", limit=50, offset=0):
    if not 1 <= limit <= 500 or offset < 0:
        raise ValueError("Choose 1..500 records and a nonnegative offset")
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='net_versions'"
    ).fetchone():
        return []
    if net_id and not (
        net_id.startswith("net_")
        and net_id[4:].isascii()
        and net_id[4:].isdigit()
        and len(net_id) < 23
    ):
        raise ValueError("Expected a project net ID such as net_0001")
    sql = "SELECT body FROM net_versions"
    args = []
    if net_id:
        sql += " WHERE serial=?"
        args.append(int(net_id[4:]))
    sql += " ORDER BY rowid DESC LIMIT ? OFFSET ?"
    return [json.loads(row[0]) for row in db.execute(sql, (*args, limit, offset))]


def sync(db, groups):
    ensure(db)
    tokens = {
        (k, i, l): t for k, i, l, t in db.execute("SELECT kind,ref,layer,token FROM net_members")
    }
    members = []
    position = {}
    for i, group in enumerate(groups):
        normalized = []
        for m in sorted(group, key=lambda n: (n["layer"], n["kind"], n["id"])):
            key = m["kind"], m["id"], m["layer"]
            if key not in tokens:
                tokens[key] = db.execute(
                    "INSERT INTO net_members(kind,ref,layer) VALUES(?,?,?)", key
                ).lastrowid
            token = tokens[key]
            position[token] = i
            normalized.append(dict(m, token=token))
        members.append(normalized)

    old = {}
    prior = {}
    anchors = defaultdict(list)
    roots = list(db.execute("SELECT serial,anchor,body FROM net_roots ORDER BY serial"))
    anchored = {position[a] for _, a, _ in roots if a in position}
    for serial, anchor, body in roots:
        record = json.loads(body)
        old[serial] = record
        for m in record["members"]:
            prior[m["token"]] = serial
        idx = position.get(anchor)
        if idx is None and record["members"]:
            # When the anchor is removed, follow the largest surviving fragment.
            remaining = Counter(
                position[m["token"]]
                for m in record["members"]
                if m["token"] in position and position[m["token"]] not in anchored
            )
            if remaining:
                idx = remaining.most_common(1)[0][0]
                anchored.add(idx)
                anchor = next(
                    m["token"] for m in record["members"] if position.get(m["token"]) == idx
                )
                db.execute("UPDATE net_roots SET anchor=? WHERE serial=?", (anchor, serial))
        if idx is not None:
            anchors[idx].append(serial)

    current = {}
    parents = defaultdict(set)
    children = defaultdict(set)
    for i, group in enumerate(members):
        if anchors[i]:
            serial = min(anchors[i])
        else:
            serial = db.execute(
                "INSERT INTO net_roots(anchor) VALUES(?)", (group[0]["token"],)
            ).lastrowid
        current[serial] = group
        for m in group:
            predecessor = prior.get(m["token"])
            if predecessor:
                parents[serial].add(predecessor)
                children[predecessor].add(serial)

    stamp = datetime.now(timezone.utc).isoformat()
    result = []
    for serial in sorted(old.keys() | current.keys()):
        previous = old.get(serial, {})
        group = current.get(serial, [])
        rev = previous.get("revision", 0)
        if previous.get("members") != group:
            rev += 1
            if not previous:
                event = "split" if parents[serial] else "created"
            elif not group:
                event = "absorbed" if children[serial] else "retired"
            elif not previous["members"]:
                event = "restored"
            elif len(parents[serial]) > 1:
                event = "merged"
            elif len(children[serial]) > 1:
                event = "split"
            else:
                event = "changed"
            data = dict(
                net_id=name(serial),
                revision=rev,
                event=event,
                at=stamp,
                members=group,
                predecessors=[name(i) for i in sorted(parents[serial])],
                successors=[name(i) for i in sorted(children[serial])],
            )
            body = json.dumps(data, separators=(",", ":"))
            db.execute("INSERT INTO net_versions VALUES(?,?,?)", (serial, rev, body))
            db.execute("UPDATE net_roots SET rev=?,body=? WHERE serial=?", (rev, body, serial))
        if group:
            result.append(dict(name=name(serial), net_id=name(serial), revision=rev, members=group))
    return result
