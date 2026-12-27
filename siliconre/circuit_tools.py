"""Typed circuit tools sharing the switch solver and drawing code with the desktop."""

from mcp.types import ToolAnnotations
import circuit_drawing as draw
import circuit_runs as runs
import circuit_store as store
from net_tools import page
import switch_sim as sim


def register(server, projects, image_result):
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @server.tool(annotations=writer)
    def create_circuit(
        source: str,
        name: str = "",
        job_id: str = "",
        index: int = 0,
        reviewed_only: bool = False,
        study_id: str = "",
        variant_id: str = "",
        variant_revision: int | None = None,
        example: str = "inverter",
        switches: list[dict[str, str]] | None = None,
        settings: dict | None = None,
    ) -> dict:
        """Save an independent circuit snapshot. Source is multilayer or active (job_id, index),
        variant (study_id, variant_id, optional variant_revision), manual (annotated MOS),
        example (inverter, nand, latch, pass), or custom (switches with id, kind, G, A, B).
        Pin values are net IDs. Set reviewed_only for reviewed multilayer contacts.
        Inputs and supplies of image-derived circuits must be set explicitly. No original links change.
        """
        p = projects.current()
        if source in ("multilayer", "active"):
            b = store.from_job(p, job_id, index, reviewed_only)
            if b["base"]["source"]["kind"] != source:
                raise ValueError("The selected job does not match the requested source")
        elif source == "variant":
            b = store.from_variant(p, study_id, variant_id, variant_revision)
        elif source == "manual":
            b = store.manual(p)
        elif source == "example":
            b = store.example(example)
        elif source == "custom":
            b = store.custom(switches)
        else:
            raise ValueError("Choose multilayer, active, variant, manual, example or custom")
        if name:
            b["name"] = name
        if settings is not None:
            b["settings"] = sim.update(b["base"], b["settings"], settings)
        return store.summary(store.save(p, b, "MCP"))

    @server.tool(annotations=reader)
    def list_circuits(circuit_id: str = "", offset: int = 0, limit: int = 50) -> list[dict]:
        """List the latest saved circuits. Give an ID to list historical revisions of one circuit."""
        return store.recent(projects.current(), circuit_id, offset, limit)

    @server.tool(annotations=reader)
    def get_circuit(
        circuit_id: str,
        revision: int | None = None,
        section: str = "nets",
        offset: int = 0,
        limit: int = 30,
    ) -> dict:
        """Inspect the frozen source and page nets, devices or settings. Values are from a fresh tick 0.
        G is the control and A/B are bidirectional. Stale indicates changes since the snapshot.
        """
        b = store.read(projects.current(), circuit_id, revision)
        c = store.effective(b)
        s = c["settings"]
        f = sim.simulate(c)[0]
        if section == "nets":
            items = [
                dict(
                    id=k,
                    label=s["names"].get(k, k),
                    value=f["values"][k],
                    drive=s["drives"].get(k, "Z"),
                    input=k in s["inputs"],
                    probe=k in s["probes"],
                    terminal_count=len(n["terminals"]),
                    terminals=n["terminals"][:64],
                    location_count=len(n["locations"]),
                    locations=n["locations"][:5],
                    border=n.get("border", False),
                    unassigned=n.get("unassigned", False),
                )
                for k, n in c["nets"].items()
            ]
        elif section == "devices":
            items = [
                dict(
                    d,
                    id=k,
                    state=f["switches"].get(k, "disabled"),
                    original=b["base"]["devices"].get(k),
                )
                for k, d in c["devices"].items()
            ]
        elif section == "settings":
            items = [dict(setting=k, value=v) for k, v in s.items()]
        else:
            raise ValueError("Select nets, devices or settings")
        return dict(store.summary(b), section=section, **page(items, offset, limit))

    @server.tool(annotations=writer)
    def configure_circuit(
        circuit_id: str,
        expected_revision: int,
        changes: dict,
        name: str = "",
        save_copy: bool = False,
    ) -> dict:
        """Save a circuit settings revision. Map entries are patched, null deletes an entry.
        drives maps net ID to '0','1','X','Z','pull0','pull1','clock','clock_n'. names maps
        net IDs to display labels. types maps switch IDs to nmos, pmos or unknown. positions
        maps IDs to [x,y]. edits maps switch ID to {kind,pins:{G,A,B}} and can add switches.
        Replace lists inputs (up to 8 truth variables), probes (up to 64) and disabled (switch IDs).
        Use save_copy to fork the requested revision. No edits to the project netlist.
        """
        p = projects.current()
        b = store.read(p, circuit_id, expected_revision)
        b["settings"] = sim.update(b["base"], b["settings"], changes)
        if name:
            b["name"] = name
        return store.summary(store.save(p, b, "MCP", save_copy))

    @server.tool(annotations=reader)
    def simulate_circuit(
        circuit_id: str,
        revision: int | None = None,
        steps: int = 1,
        vectors: list[dict[str, str]] | None = None,
        truth_inputs: list[str] | None = None,
        initial: dict[str, str] | None = None,
        probes: list[str] | None = None,
        changes: dict | None = None,
        start_tick: int = 0,
        limit: int = 96,
        offset: int = 0,
        frame_limit: int = 32,
    ) -> dict:
        """Simulate ideal two-way MOS switches. No analog timing. Use 1..256 steps, OR a list
        of cumulative drive patches (vectors), OR independent truth rows for 1..8 truth_inputs.
        initial seeds feedback, floating nets become Z. clocks start low (clock_n high).
        changes applies temporary settings as in configure_circuit. Probes use IDs, not labels.
        X includes unknowns, possible conflicts and unresolved oscillation. Read status each step.
        """
        b = store.read(projects.current(), circuit_id, revision)
        c = store.effective(b, changes)
        frames = sim.simulate(c, steps, vectors, truth_inputs, initial, limit, start_tick)
        result = runs.trace(c, frames, probes)
        data = page(result.pop("frames"), offset, frame_limit)
        return dict(
            store.summary(b),
            **{k: v for k, v in result.items() if k != "electrically_verified"},
            frames=data["items"],
            total=data["total"],
            next_offset=data["next_offset"],
        )

    @server.tool(annotations=reader)
    def get_circuit_diagram(
        circuit_id: str,
        revision: int | None = None,
        net_id: str = "",
        device_id: str = "",
        steps: int = 1,
        vectors: list[dict[str, str]] | None = None,
        truth_inputs: list[str] | None = None,
        changes: dict | None = None,
        initial: dict[str, str] | None = None,
        frame: int = -1,
        start_tick: int = 0,
        max_side: int = 1280,
        show_waveform: bool = True,
    ):
        """Render a PNG schematic and optional digital probe traces. Select a frame, -1 for last.
        Focus a net or device to navigate large circuits. Dots denote junctions. Full model is solved.
        """
        b = store.read(projects.current(), circuit_id, revision)
        c = store.effective(b, changes)
        states = sim.simulate(c, steps, vectors, truth_inputs, initial, start_tick=start_tick)
        if not -1 <= frame < len(states):
            raise ValueError("Choose an existing frame")
        frame = frame % len(states)
        f = states[frame]
        d = draw.schematic(c, f, net_id, device_id)
        meta = dict(
            store.summary(b),
            visible_devices=d.visible,
            visible_nets=d.nets,
            positions=d.positions,
            frame=frame,
            status=f["status"],
            tick=f["tick"],
            conflicts=f["conflicts"][:32],
            levels={k: f["values"][k] for k in d.nets},
        )
        images = [("Switch schematic", draw.bitmap(d, max_side), None)]
        if show_waveform and len(states) > 1:
            w = draw.waveform(c, states, runs.pins(c), frame)
            images.append(("Probe levels by sample", draw.bitmap(w, max_side), None))
        return image_result(meta, images)

    @server.tool(annotations=reader)
    def get_circuit_source(
        circuit_id: str,
        revision: int | None = None,
        net_id: str = "",
        device_id: str = "",
        index: int = 0,
        window: int = 160,
    ):
        """Show the source tile and marked position for one original net or switch. Index is zero-based."""
        p = projects.current()
        b = store.read(p, circuit_id, revision)
        meta, gray, marked = store.evidence(p, b, net_id, device_id, index, window)
        return image_result(meta, [("Source", gray, None), ("Original location", marked, None)])

    @server.tool(annotations=reader)
    def compare_circuits(
        circuit_id: str,
        other_id: str,
        inputs: list[str],
        outputs: list[str],
        other_inputs: list[str] | None = None,
        other_outputs: list[str] | None = None,
        revision: int | None = None,
        other_revision: int | None = None,
    ) -> dict:
        """Compare two saved snapshots or revisions with the same truth vectors. Map ordered
        inputs and outputs explicitly for different net IDs. Conflicts, X and Z are inconclusive."""
        p = projects.current()
        a = store.read(p, circuit_id, revision)
        b = store.read(p, other_id, other_revision)
        return dict(
            runs.compare(
                store.effective(a), store.effective(b), inputs, outputs, other_inputs, other_outputs
            ),
            first=store.summary(a),
            second=store.summary(b),
        )
