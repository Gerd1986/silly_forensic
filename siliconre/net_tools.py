"""MCP tools for parallel, revision-checked structural models."""

from mcp.types import ToolAnnotations
import analysis_jobs as jobs
import net_history
import net_models as logic
import net_variants as variants


def page(items, offset, limit):
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Choose 1..100 entries with a nonnegative offset")
    return dict(
        total=len(items),
        items=items[offset : offset + limit],
        next_offset=offset + limit if offset + limit < len(items) else None,
    )


def register(server, projects, image_result):
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @server.tool(annotations=reader)
    def get_net_history(net_id: str = "", limit: int = 50, offset: int = 0) -> list[dict]:
        """Trace accepted net IDs through merges, splits and restorations, newest first.
        Call list_reconstructed_nets first to checkpoint a legacy project.
        """
        with jobs.connection(projects.current()) as db:
            return net_history.history(db, net_id, limit, offset)

    @server.tool(annotations=writer)
    def create_net_study(name: str, job_id: str = "", index: int = 0) -> dict:
        """Make A/B models from a multilayer scan, Active region or the accepted graph if job_id is empty.
        A uses image links and first contact alternatives, B separates links. Neither edits accepted connections.
        """
        return variants.create(projects.current(), name, job_id, index)

    @server.tool(annotations=reader)
    def list_net_studies(limit: int = 50, offset: int = 0) -> list[dict]:
        """List saved studies with stable variant IDs and latest revisions."""
        return variants.recent(projects.current(), limit, offset)

    @server.tool(annotations=reader)
    def get_net_study(
        study_id: str, section: str = "questions", offset: int = 0, limit: int = 30
    ) -> dict:
        """Page questions, terminals or observations. Use exact question IDs and choices.
        Questions share observations. The alternatives in each model are independent.
        """
        base, models, stale = variants.read(projects.current(), study_id)
        sections = dict(
            questions=base["questions"],
            terminals=[dict(id=k, **v) for k, v in base["nodes"].items()],
            observations=base["observations"],
        )
        if section not in sections:
            raise ValueError("Choose questions, terminals or observations")
        return dict(
            variants.summary(base, models),
            stale=stale,
            section=section,
            **page(sections[section], offset, limit),
        )

    @server.tool(annotations=writer)
    def add_net_question(
        study_id: str,
        expected_revision: int,
        kind: str,
        terminals: list[str],
        note: str,
        point: list[float] | None = None,
    ) -> dict:
        """Add a shared link question for two terminals or a polarity question for one output.
        Use the study revision. Optional inspection point [x,y] is on the first terminal's layer.
        A new question starts open in every model. Polarity is an assumption, not simulated behavior.
        """
        return variants.update(
            projects.current(),
            study_id,
            expected_revision,
            kind,
            ends=terminals,
            note=note,
            point=point,
        )

    @server.tool(annotations=writer)
    def save_net_variant(
        study_id: str,
        variant_id: str,
        expected_revision: int,
        changes: dict[str, str],
        note: str,
        fork_name: str = "",
        expected_study_revision: int | None = None,
    ) -> dict:
        """Append a model revision or fork with a unique fork_name, leaving the parent intact.
        Pass variant revision and changes as question ID to exact choice, e.g. {"Q1":"join"}.
        An empty choice reopens that question. Use expected_study_revision to guard shared observations.
        """
        return variants.edit(
            projects.current(),
            study_id,
            variant_id,
            expected_revision,
            changes,
            note,
            fork_name,
            expected_study_revision=expected_study_revision,
        )

    @server.tool(annotations=writer)
    def record_net_observation(
        study_id: str, expected_revision: int, question_id: str, answer: str, note: str
    ) -> dict:
        """Record independent evidence against all variants using the study revision.
        Use a listed choice or an empty string to withdraw the current observation. Explain the evidence.
        """
        return variants.update(
            projects.current(),
            study_id,
            expected_revision,
            "observation",
            question_id=question_id,
            answer=answer,
            note=note,
        )

    @server.tool(annotations=reader)
    def get_net_variant(
        study_id: str,
        variant_id: str,
        revision: int | None = None,
        section: str = "nets",
        offset: int = 0,
        limit: int = 30,
    ) -> dict:
        """Read a proposed netlist. Sections nets, devices, decisions, checks, conflicts, polarity, history.
        Omit revision to check the latest model against current observations. Explicit revisions use evidence at save time.
        """
        p = projects.current()
        if section == "history":
            return dict(history=variants.history(p, study_id, variant_id, limit, offset))
        result = variants.export(p, study_id, variant_id, revision)
        s, m = result["netlist"], result["variant"]
        rows = {k: s[k] for k in ("nets", "devices", "checks", "conflicts")}
        rows["decisions"] = [
            dict(question=k, choice=m["answers"].get(k), prediction=v)
            for k, v in s["predictions"].items()
        ]
        rows["polarity"] = [dict(net=k, assumption=v) for k, v in s["polarity"].items()]
        if section not in rows:
            raise ValueError("Unknown variant section")
        return dict(
            study_id=study_id,
            variant_id=variant_id,
            name=m["name"],
            revision=m["revision"],
            study_revision=result["study"]["revision"],
            stale=result["stale"],
            electrically_verified=False,
            conflicts=len(s["conflicts"]),
            unanswered=len(s["open_questions"]),
            section=section,
            **page(rows[section], offset, limit),
        )

    @server.tool(annotations=reader)
    def compare_net_variants(
        study_id: str, variant_ids: list[str] | None = None, offset: int = 0, limit: int = 20
    ) -> dict:
        """Compare two to 32 latest models within a study. Default all. Deltas refer to the first model.
        Answer vectors follow variant order. Next site ranks questions separating non-conflicting models.
        Scores measure model disagreement, not physical certainty or simulated operation.
        """
        base, models, stale = variants.read(projects.current(), study_id, variant_ids)
        result = logic.compare(base, models)
        for row in result["variants"]:
            for key in ("merges", "splits", "conflicts", "warnings"):
                row[key + "_count"] = len(row[key])
                row[key] = row[key][:10]
        if stale:
            result["next_site"] = None
        differences = result.pop("differences")
        return dict(
            result,
            study_id=study_id,
            study_revision=base["revision"],
            stale=stale,
            differences=page(differences, offset, limit),
        )

    @server.tool(annotations=reader)
    def get_net_variant_preview(study_id: str, question_id: str = "", mode: str = "overlay"):
        """Inspect the marked source region for a question. Empty ID selects the best discriminating site.
        Choose overlay, marked (grayscale with guides) or plain (unmarked scan image). Lines are inspection guides.
        """
        p = projects.current()
        base, models, stale = variants.read(p, study_id)
        if stale:
            raise ValueError(stale)
        q = (
            next((q for q in base["questions"] if q["id"] == question_id), None)
            if question_id
            else logic.compare(base, models)["next_site"]
        )
        if not q:
            raise ValueError("No matching or discriminating question")
        meta, im = variants.preview(p, base, q, mode)
        label = (
            "Unmarked scan image"
            if mode == "plain"
            else "Yellow ring = inspection site. Lines are guides."
        )
        return image_result(meta, [(label, im, None)])
