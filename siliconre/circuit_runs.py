"""Probe traces, experiment comparison and digital waveform export."""

import csv
import io
import re
import switch_sim as sim


def pins(circuit, probes=None):
    if probes is None:
        probes = circuit["settings"]["probes"] or list(circuit["nets"])[:16]
    if not probes:
        raise ValueError("Select at least one output or probe")
    return sim.identifiers(probes, circuit["nets"], sim.MAX_PROBES, "Probe nets")


def trace(circuit, frames, probes=None):
    probes = pins(circuit, probes)
    rows = []
    for f in frames:
        row = dict(
            tick=f["tick"],
            step=f["step"],
            status=f["status"],
            iterations=f["iterations"],
            levels={k: f["values"][k] for k in probes},
            drives={k: v for k, v in f["drives"].items() if k in probes},
        )
        for name in (
            "conflicts",
            "possible_conflicts",
            "unstable",
            "floating",
            "unknown",
            "uncertain",
        ):
            row[name] = f[name][:16]
            row[name + "_count"] = len(f[name])
        rows.append(row)
    return dict(
        probes=probes,
        frames=rows,
        settled=all(f["status"] == "stable" for f in frames),
        electrically_verified=False,
        model="Ideal bidirectional switches · discrete steps, no calibrated delay",
    )


def compare(first, second, inputs, outputs, other_inputs=None, other_outputs=None):
    """Match ordered signal IDs explicitly, never by position in a netlist."""
    if not inputs or not outputs:
        raise ValueError("Select truth inputs and output probes for both circuits")
    other_inputs = inputs if other_inputs is None else other_inputs
    other_outputs = outputs if other_outputs is None else other_outputs
    if len(inputs) != len(other_inputs) or len(outputs) != len(other_outputs):
        raise ValueError("Match each input and output to a net in the second circuit")
    for circuit, ins, outs in [(first, inputs, outputs), (second, other_inputs, other_outputs)]:
        pins(circuit, outs)
        if set(ins) & set(outs):
            raise ValueError("Output probes cannot also be driven truth inputs")
    a, b = sim.simulate(first, truth_inputs=inputs), sim.simulate(second, truth_inputs=other_inputs)
    rows = []
    counts = dict(match=0, different=0, inconclusive=0)
    for left, right in zip(a, b):
        values = "".join(left["drives"][k] for k in inputs)
        l = "".join(left["values"][k] for k in outputs)
        r = "".join(right["values"][k] for k in other_outputs)
        unsafe = any(
            f["status"] != "stable" or f["conflicts"] or f["possible_conflicts"]
            for f in (left, right)
        )
        if unsafe or any(c in "XZ" for c in l + r):
            state = "inconclusive"
        elif l != r:
            state = "different"
        else:
            state = "match"
        counts[state] += 1
        rows.append(dict(inputs=values, first=l, second=r, state=state))
    return dict(
        counts=counts,
        rows=rows,
        inputs=inputs,
        outputs=outputs,
        other_inputs=other_inputs,
        other_outputs=other_outputs,
        electrically_verified=False,
    )


def export_csv(circuit, frames):
    fields = pins(circuit)
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(
        ["Step", "Tick", "Status", "Rounds", "Conflicts", "Possible conflicts", *fields]
    )
    for f in frames:
        writer.writerow(
            [
                f["step"],
                f["tick"],
                f["status"],
                f["iterations"],
                " ".join(f["conflicts"]),
                " ".join(f["possible_conflicts"]),
                *(f["values"][k] for k in fields),
            ]
        )
    return out.getvalue()


def vcd(circuit, frames):
    fields = pins(circuit)
    names = circuit["settings"]["names"]
    lines = [
        "$version SiliconRE 2.0 $end",
        "$comment One index per sample. Timescale is nominal only. $end",
        "$timescale 1 ns $end",
        "$scope module draft $end",
    ]
    for i, k in enumerate(fields):
        label = re.sub(r"[^a-zA-Z0-9_]", "_", names.get(k, k))
        lines.append(f"$var wire 1 n{i} p{i}_{label} $end")
    lines.extend(["$upscope $end", "$enddefinitions $end"])
    previous = {}
    for i, frame in enumerate(frames):
        lines.append("#" + str(i))
        if i == 0:
            lines.append("$dumpvars")
        for j, k in enumerate(fields):
            level = frame["values"][k]
            if previous.get(k) != level:
                lines.append(f"{level.lower()}n{j}")
            previous[k] = level
        if i == 0:
            lines.append("$end")
    return "\n".join(lines) + "\n"
