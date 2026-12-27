"""Known CMOS truth tables, conditional conduction, feedback and experiment limits."""

import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
import circuit_drawing as draw
import circuit_store as store
import circuit_runs as runs
import switch_sim as sim


def device(key, kind, g, a, b):
    return dict(id=key, kind=kind, G=g, A=a, B=b)


def build(devices, drives):
    return store.effective(store.custom(devices), dict(drives=drives))


def levels(frames, k):
    return "".join(f["values"][k] for f in frames)


class SwitchTests(unittest.TestCase):
    def test_inverter_nand_and_transmission_gate(self):
        for name, output, truth in (
            ("inverter", "OUT", "10"),
            ("nand", "Y", "1110"),
            ("pass", "Q", "0Z001Z11"),
        ):
            c = store.effective(store.example(name))
            f = sim.simulate(c, truth_inputs=c["settings"]["inputs"])
            self.assertEqual(levels(f, output), truth)
            self.assertTrue(all(v["status"] == "stable" and not v["conflicts"] for v in f))

    def test_chained_inverters_propagate_in_both_polarities(self):
        devices = []
        for i in range(12):
            devices.extend(
                [
                    device("P" + str(i), "pmos", f"D{i}", "VDD", f"D{i + 1}"),
                    device("N" + str(i), "nmos", f"D{i}", "GND", f"D{i + 1}"),
                ]
            )
        c = build(devices, {"VDD": "1", "GND": "0"})
        result = sim.simulate(c, truth_inputs=["D0"])
        self.assertEqual(levels(result, "D11"), "10")
        self.assertEqual(levels(result, "D12"), "01")
        self.assertGreater(result[0]["iterations"], 10)
        limited = sim.simulate(c, vectors=[{"D0": "0"}], limit=3)[0]
        self.assertEqual(limited["status"], "limit")
        self.assertEqual(limited["values"]["D12"], "X")

    def test_latch_holds_and_table_rows_are_independent(self):
        c = store.effective(store.example("latch"))
        f = sim.simulate(
            c, vectors=[{}, {"SET_N": "1"}, {"RESET_N": "0"}, {"RESET_N": "1"}, {"SET_N": "0"}]
        )
        self.assertEqual(levels(f, "Q"), "11001")
        self.assertEqual(levels(f, "QN"), "00110")
        table = sim.simulate(c, truth_inputs=["SET_N", "RESET_N"])
        self.assertEqual(levels(table, "Q"), "110X")
        self.assertEqual(levels(table, "QN"), "101X")
        seeded = sim.simulate(
            c, initial={"Q": "0", "QN": "1"}, vectors=[{"SET_N": "1", "RESET_N": "1"}]
        )[0]
        self.assertEqual(seeded["values"]["Q"], "0")

    def test_unknown_switch_is_conditional_and_gate_is_insulated(self):
        for kind, g in (("unknown", "0"), ("unknown", "1"), ("nmos", "X"), ("pmos", "Z")):
            c = build([device("M", kind, "G", "A", "B")], {"G": g, "A": "1"})
            f = sim.simulate(c)[0]
            self.assertEqual(f["values"], dict(G=g, A="1", B="X"))
            self.assertEqual(f["switches"]["M"], "maybe")
            self.assertIn("B", f["uncertain"])
        c = build([device("Q", "nmos", "G", "A", "B")], {"G": "1"})
        self.assertEqual(sim.simulate(c)[0]["values"], dict(G="1", A="Z", B="Z"))

    def test_weak_pull_vs_active_drive_conflict_and_release(self):
        c = build([device("Q", "nmos", "E", "D", "Q")], {"D": "0", "Q": "pull1", "E": "1"})
        f = sim.simulate(
            c, vectors=[{}, {"E": "0"}, {"E": "X"}, {"Q": "1", "E": "1"}, {"Q": "Z", "E": "0"}]
        )
        self.assertEqual(levels(f, "Q"), "01XXZ")
        self.assertFalse(f[0]["conflicts"])
        self.assertEqual(set(f[3]["conflicts"]), {"Q", "D"})
        self.assertEqual(f[3]["values"]["D"], "X")
        self.assertFalse(f[-1]["conflicts"])

    def test_possible_short_does_not_change_supply_or_unrelated_branch(self):
        c = build(
            [device("Q", "unknown", "G", "P", "N"), device("B", "nmos", "P", "P", "O")],
            {"P": "1", "N": "0"},
        )
        f = sim.simulate(c)[0]
        self.assertEqual(set(f["possible_conflicts"]), {"P", "N"})
        self.assertFalse(f["conflicts"])
        self.assertEqual(f["values"]["O"], "1")

    def test_feedback_cycle_reports_unknown_instead_of_arbitrary_phase(self):
        c = build(
            [device("P", "pmos", "O", "V", "O"), device("N", "nmos", "O", "O", "G")],
            {"V": "1", "G": "0"},
        )
        f = sim.simulate(c, initial={"O": "0"})[0]
        self.assertEqual(f["status"], "cycle")
        self.assertEqual(f["unstable"], ["O"])
        self.assertEqual(f["values"]["O"], "X")

    def test_clock_phase_and_bidirectional_conduction(self):
        c = store.effective(store.example("pass"))
        self.assertEqual(levels(sim.simulate(c, steps=6), "Q"), "Z1Z1Z1")
        self.assertEqual(levels(sim.simulate(c, steps=2, start_tick=7), "Q"), "1Z")
        c = build([device("M", "nmos", "E", "D", "Q")], {"E": "1", "Q": "0"})
        self.assertEqual(sim.simulate(c)[0]["values"]["D"], "0")

    def test_experiment_changes_are_isolated_and_comparisons_explicit(self):
        b = store.example("inverter")
        c = store.effective(b)
        other = store.effective(b, dict(disabled=["P1"], drives={"OUT": "pull0"}))
        self.assertFalse(c["devices"]["P1"]["disabled"])
        self.assertEqual(
            runs.compare(c, other, ["IN"], ["OUT"])["counts"],
            dict(match=1, different=1, inconclusive=0),
        )
        floating = store.effective(b, dict(disabled=["P1"]))
        self.assertEqual(runs.compare(c, floating, ["IN"], ["OUT"])["counts"]["inconclusive"], 1)
        mapped = build(
            [device("p", "pmos", "I", "V", "Y"), device("n", "nmos", "I", "Y", "G")],
            {"V": "1", "G": "0"},
        )
        self.assertEqual(
            runs.compare(c, mapped, ["IN"], ["OUT"], ["I"], ["Y"])["counts"]["match"], 2
        )

    def test_invalid_stimulus_and_settings(self):
        b = store.example("inverter")
        c = store.effective(b)
        for kw in [
            dict(steps=300),
            dict(vectors=[{"BAD": "1"}]),
            dict(start_tick=-1),
            dict(limit=0),
            dict(initial={"IN": "bad"}),
            dict(truth_inputs=[]),
            dict(truth_inputs=["IN", "IN"]),
            dict(truth_inputs=["OUT"], vectors=[{}]),
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                sim.simulate(c, **kw)
        for opts in [
            dict(names={"OUT": "VDD"}),
            dict(foo=[]),
            dict(disabled=["foo"]),
            dict(probes=["none"]),
            dict(positions={"P1": [float("nan"), 1]}),
            dict(types={"P1": "BAD"}),
            dict(drives={"OUT": "Q"}),
            dict(edits={"Z": {"kind": "nmos", "pins": {}}}),
        ]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                store.effective(b, opts)

    def test_diagram_selection_svg_escaping_vcd_and_csv(self):
        c = store.effective(
            store.example("inverter"), dict(names={"OUT": "Y<&>"}, drives={"IN": "clock"})
        )
        frames = sim.simulate(c, 4)
        dr = draw.schematic(c, frames[0], focus_net="OUT")
        self.assertEqual(set(dr.visible), {"P1", "N1"})
        self.assertEqual(dr.hit(*dr.positions["P1"]), ("device", "P1"))
        self.assertEqual(draw.bitmap(dr, 768).shape[2], 3)
        text = draw.svg(dr)
        ElementTree.fromstring(text)
        self.assertIn("Y&lt;&amp;&gt;", text)
        self.assertIn("0n0", runs.vcd(c, frames))
        self.assertIn("#3", runs.vcd(c, frames))
        self.assertEqual(len(runs.export_csv(c, frames).splitlines()), 5)
        self.assertEqual(draw.waveform(c, frames).hit(148, 35), ("frame", "0"))

    def test_large_circuit_view_follows_selection_but_solver_uses_all_devices(self):
        c = build(
            [device(f"M{i}", "nmos", "gate", f"P{i}", f"P{i + 1}") for i in range(35)],
            {"gate": "1", "P0": "1"},
        )
        f = sim.simulate(c)[0]
        self.assertEqual(f["values"]["P35"], "1")
        dr = draw.schematic(c, f, focus_net="P35")
        self.assertIn("M34", dr.visible)
        self.assertLessEqual(len(dr.visible), 14)
