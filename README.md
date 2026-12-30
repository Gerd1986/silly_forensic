# silly_forensic / SiliconRE

Windows-first SEM delayering reverse-engineering prototype.

## SiliconRE 2.2.0 · local Active and transistor analysis

The [Windows x64 release](https://github.com/Gerd1986/silly_forensic/releases/tag/v2.2.0)
includes a portable bundle with separate desktop and MCP directories. Extract the entire
archive before launching either executable. See the [German setup guide](docs/MCP-Setup-DE.txt).

### Inspect an optical crossing

Open **Analysis → Active and transistor scanner…**. The desktop and the
project assistant enable adaptive analysis for new scans. In MCP use
`start_active_scan(layer="Poly", rois=[[0,0,512,512]], adaptive=True)`.
The MCP default remains compatible with existing calls. Fixed cutoffs take
precedence over local thresholds. A registered Active or well mask takes
precedence over the corresponding inferred plane.

- Follow the occupied row centers through sloping Poly. Inspect Active,
  Poly, contact hints and broad well hypotheses independently. Possible
  bridges flag narrow joins between larger cores while retaining the mask.
- Review first-failure codes, measured values and locations with
  `list_active_diagnostics(job_id=…, section="rejections")`. Additional
  sections are `merged_regions` and `finger_groups`. Rejection counts and
  masks cover all evaluated components. Detail pages cover the first 2,000
  per region, with a truncation flag. Segmentation can miss a structure
  entirely before there is a component to reject.
- View `rejected` and `merged` with `get_active_preview`. Request
  `include_outlines=True` in `list_active_candidates` for centerline points.
  Similarity uses the nearest other gate patch in the same ROI under R0,
  MX, MY and R180. Neighbouring parallel crossings in one OD area can form
  a visual group. Common Poly in the mask is a separate observation.
- Optical confidence combines bank support (40%), extension (30%), fill
  (20%) and observed contact sides (10%). Inferred OD and suspected bridges
  scale the score by 0.85 and 0.75 respectively. These are review heuristics.
  No score, group, mask or model assigns an electrical connection.

### Optional local learning

Use **Local model…** or `train_active_model(source="reviews")` for confirmed
and rejected transistor reviews. The GUI also reads labelled CSV or JSON.
MCP accepts `source="regions", samples=[…]` with the same fields. Each row
has layer, x, y, width, height, label (1 or 0), group and optional axis
(vertical or horizontal). Supply at least two examples per class and group
related patches together. For an existing 89 × 321 reference catalogue, use
`source="catalog", folder="…"` with Katalog.json and Referenzen.zip in an
allowed source folder. These labels compare provisional standard-cell sites
to inter-band controls. Use the same image scale and check the domain shift.

The local ridge classifier uses normalized 9 × 9 image samples and scale
features. Validation holds out whole source groups when possible. Check
`get_active_model()` before enabling `use_model=True`. The chosen numerical
model is pinned to each scan. Model support is separate from the geometry
score and never changes masks, reviews or nets. No outside service or extra
Python package is required. Existing results remain readable. Restart
unfinished scans from older detector versions to obtain fresh diagnostics.

### Start a project in one operation

Open **Project → Project assistant…**, select the folder containing the layer
directories, choose a fresh project name and click **Create and run**. **Check
folders** is an optional preview. The assistant uses the same durable job queue
and inspection dialogs as the individual tools. Reopen the assistant to check
progress, open the HTML report or review the stack, Active scan and net drafts.
The desktop and MCP client each select their own project.

From MCP, a single write call starts the whole workflow.

```text
start_project_assistant(name="SiFo_New")
```

- **Inputs** — The first configured image and project roots default to
  `Downloads/bildlayer` and `Documents/SiliconRE` under the user profile. The
  assistant recognizes Poly (or Polysilicon), M1 (or Metal 1) and consecutive
  metals through M5, ignoring case. Specify `folder` and `parent` to change roots
  within the configured directories. Use `folders=["gate","metal-a","metal-b"]`
  to map custom direct subfolders to Poly, M1, M2 in that order. Additional
  directories are listed as skipped. An existing project is never replaced.
- **Import** — A single image stays linked at its original path. Complete
  `Tile_ROW-COL` grids use native mosaic stitching, including uint16 grayscale
  and optional `overlap_percent=[x,y]`. Small unordered 8-bit sets use image
  matching (up to 48 files, 24 MP per frame, 96 MP combined). Missing grid
  cells, duplicate coordinates or unmatched frames require correction.
- **Registration** — The worker samples native contrast, intensity limits and
  neighbour differences, then fits a Poly-referenced precision stack. By default
  it selects a passing proposal only if the selection has never been changed.
  With `auto_activate=false`, or if quality checks fail, the independent Poly
  scan still runs. Activate a passing precision model for those layers and
  resume the assistant before drafting nets. There is no implicit identity fit.
- **Scope** — Default scan pitch is 22 px. The assistant ranks disjoint Poly windows
  by sampled contrast, edge strength and clipping, then chooses up to three
  windows (each at most 512 × 512 px). Set `max_regions` to 1–16, or specify
  `rois=[[x,y,w,h],...]` with 1–16 disjoint regions, 8–1536 px per side. The
  report records exact coverage. Quality samples and image-derived candidates
  require review. Net drafts are independent per region. The assistant never
  accepts a contact, transistor or connection into the reviewed graph.
- **Progress and recovery** — `preview_project_assistant()` is optional and
  read-only. Read `get_project_assistant()` in the active project, optionally
  with `job_id` and `include_samples=true`. Use the assistant ID with
  `pause_analysis`, `resume_analysis` or `cancel_analysis`. A pause also stops
  the current subtask at its checkpoint. An unfinished mosaic restarts from
  its original tiles. Published layers stay in place. Cancellation is final.
  See `reports/Project-Assistant.html` and `reports/Project-Assistant.json` in
  the project for snapshots and job IDs. Client approval prompts depend on
  client settings. The workflow does not modify those settings.

### Explore a schematic and simulate a circuit

**First run.** Open a project, choose **Analysis → Schematic and simulation…** and
select **Open source… → Examples → CMOS NAND**. Double-click A and B on the
drawing or select an input on the left and press **Toggle**. Check **Truth table**.
With inputs 00, 01, 10 and 11 the Y column reads 1, 1, 1 and 0. Try **Transmission
gate** with **Run** to see a high level alternating with a floating output.

**Your project.** Choose **Simulate…** in Multilayer nets, the Active scanner or the
**Netlist and revisions** tab of Net variants. The main dialog can also load manual
MOS annotations, stored experiments, active scans and reconstructions. The first
opening shows an example when no saved experiment exists. Check the source above
the circuit before interpreting results.

- Multilayer imports the current review state. Enable **Reviewed links only** before
  opening to exclude unreviewed connections. Unmapped terminals become separate
  open nets. Active imports proposed links and the first contact choices. A net
  variant uses its own connections and device types. Unanswered links are separate.
  Manual MOS annotations use accepted trace IDs and map drain/source to A/B.
- Choose a net, name it and use **Drive** to assign supplies, inputs or weak pulls.
  Click **Apply**. Mark up to eight truth variables and 64 waveform probes. A source
  derived from real images starts with no inferred voltage supplies. Under
  **Switches**, set nmos or pmos where justified. Unspecified devices remain unknown.
  You can isolate, add, rewire or restore individual switches in the experiment.
- **Inspect original position…** shows a source crop and its marked counterpart.
  This refers to the original evidence, even for an experimentally rewired device.
  Click wires, net labels and transistors to navigate. Drag a switch to reposition
  it. Drag the background to pan, scroll to zoom, right-click to fit. Only marked
  dots are junctions. For large graphs the drawing shows up to 14 switches in the
  selected neighborhood. Search by ID or label to navigate. The full model is solved.
- **Reset** starts at tick zero with current settings. **Step** and **Run** advance
  the experiment. A drive change starts another sample. Select a waveform column
  or a row in **Samples** to inspect that state. Advancing there replaces subsequent
  samples. The display retains the most recent 256 samples. **Truth table** starts
  each vector independently with clocks at tick zero. **Compare…** checks a second
  saved circuit or revision with ordered input and output mappings. X, Z, contention,
  possible shorts or unstable states make a comparison inconclusive.
- **Save** records an immutable source snapshot and a revision of switch choices,
  positions, labels, drives and probes in the project database. **Save copy…** forks
  an experiment. A changed source is marked as historical. Reopen the current source
  to pick up changes. Existing source images, original net studies, reviewed links
  and annotations stay intact. The annotation reset retains saved circuits.
  **Export…** writes SVG or PNG of the visible schematic, CSV or VCD of the probes,
  or JSON with the full experiment and current sample history. Save settings to resume
  configuration and export JSON to retain a specific run.

**Model limits.** This is a four-state, zero-delay digital switch model. NMOS conducts
at gate 1 and PMOS at 0. Both conduct in either direction between A and B. Definite
drives outrank weak pulls. Z means floating. X means unknown, including conflicting
drives. Uncertain connections can propagate X. Diagnostics separate actual conflicts
from possible shorts. The preceding sample seeds feedback. Undriven floating nets
do not retain charge. Cycles and the settling limit are reported explicitly.
The two inputs of the example SR latch are active low. Set SET_N low and RESET_N
high, release both high, then set RESET_N low and release it. Q should read 1,1,0,0.
Avoid driving both low in normal operation. The model omits analog voltages, body
effects, current, capacitance and process-specific timing. VCD uses a nominal
1 ns index per sample solely for waveform viewers. Verify physical conclusions
separately. Each model is bounded to 8192 nets and 2048 switches. Run smaller
regions or shorter sequences if the simulation work limit is reached.

#### MCP circuit workflow

All project writes are opt-in. The following calls illustrate the arguments.
Substitute the returned IDs and revisions. Use net IDs for drives and probes even
after assigning display names.

```python
create_circuit(source="example", example="nand", name="NAND check")
list_circuits()
get_circuit(circuit_id="id", section="devices")
simulate_circuit(circuit_id="id", truth_inputs=["A","B"], probes=["A","B","Y"])
configure_circuit(circuit_id="id", expected_revision=1,
                  changes={"drives":{"A":"clock","B":"1"},"probes":["A","B","Y"]})
get_circuit_diagram(circuit_id="id", steps=8, net_id="Y")
simulate_circuit(circuit_id="id", vectors=[{"A":"0"},{"A":"1"},{"B":"0"}])
compare_circuits(circuit_id="id", revision=1, other_id="id", other_revision=2,
                 inputs=["A","B"], outputs=["Y"])

create_circuit(source="multilayer", job_id="scan-id", reviewed_only=True)
get_circuit_source(circuit_id="scan-circuit-id", device_id="T1")
create_circuit(source="variant", study_id="study-id", variant_id="variant-id")
create_circuit(source="active", job_id="active-id", index=0)
create_circuit(source="manual")
create_circuit(source="custom", switches=[
    {"id":"M1","kind":"nmos","G":"EN","A":"DATA","B":"Q"}],
    settings={"drives":{"EN":"clock","DATA":"1"},"probes":["EN","Q"]})
```

Configuration maps are patched by key. Use null to clear a mapping. Lists are
replaced as a whole. Use drives 0, 1, X, Z, pull0, pull1, clock, clock_n as strings.
Types are nmos, pmos or unknown. The simulation and diagram tools accept temporary
changes, initial feedback levels and up to 256 cumulative vectors. Read the next
page with offset and frame_limit. list_circuits(circuit_id=...) lists revisions.
MCP and the desktop use the same project-local store, solver and diagram layout.

### Reconstruct and check a circuit region

1. Back up the project. Verify the registration of all participating layers, including
   any masks. The selected precision stack or saved alignments map the images to the
   first conductor. **Identical pixel grids** bypasses these transforms and is only
   suitable for images already on exactly the same grid.
2. Zoom into a region on the reference. Choose **Analysis → Multilayer nets… → New scan…**.
   For transistor terminals, choose an Active job and region or start directly from
   **Multilayer nets…** in the Active scanner. This locks the region and Poly mask
   and uses the associated OD and contact data. A normal image scan needs no Active job.
3. Enter 2–6 consecutive conducting layers in physical order, for example Poly, M1,
   M2, M3. Use a region of 8–1536 pixels per side. The source crop is limited to 4 MP
   per layer. Choose bright or dark foreground, a native 8/16-bit cutoff or automatic
   Otsu threshold, and the minimum island area. An optional bright via mask in a row
   describes the transition to the next conductor. Leave it blank for detection.
4. **Start scan** runs in the project queue. It labels four-connected islands on
   original pixels, then maps the labels to the reference. In an Active region Poly
   separates the diffusion banks. The scan records the gate (G) and banks (A/B)
   without assuming a device type or source/drain order. Check edge flags and
   warnings about clipped material, unresolved pins and possible shorted banks.
5. On **Vias**, use **Inspect site** to compare locations in both layers. An overlap
   alone never joins two layers. Masks, paired project evidence or uniquely matched
   compact peaks can propose links with supported landings. Ambiguous sites stay open.
   Missing landings, excessive distance and rejected evidence block the link. Tolerance
   is measured in reference pixels. Review, reject or reset a site to recompute the
   draft. **Reviewed links only** includes just the sites you accepted in this run.
6. Select a net, click a layer or pick components from **Conductors**. **Trace path**
   finds a route using the fewest enabled contacts. **Export…** saves the current
   net table as CSV or the complete draft and history as JSON. **Net variants…**
   starts a comparison with the current links in A and separated inter-layer links
   in B. Multiple vias with the same endpoints share one connectivity question.

These are local image hypotheses. A trace can continue outside the region. A missing
path does not prove isolation. The accepted project graph and original images are
unchanged. Net IDs apply to the current run and review state. Review history is
retained. A change to registration, images, input evidence or Active reviews requires
a new scan. Older saved drafts remain viewable. A new review makes dependent
variant studies stale.

#### MCP workflow for 1.21

Use the IDs returned by your project. The job summary describes the initial draft.
Read the current review state with get_multilayer_scan.

```python
start_multilayer_scan(layers=["Poly","M1","M2","M3"], active_job_id="active-id", active_index=0)
# Alternative with an explicit via mask and no devices
start_multilayer_scan(layers=["M1","M2"], roi=[100,100,320,640], via_masks=["V12"])
get_analysis_job(job_id="scan-id")
get_multilayer_scan(job_id="scan-id", section="links", state="proposed")
get_multilayer_preview(job_id="scan-id", link_id="V1.1", layer="M1", window=160)
locate_multilayer_point(job_id="scan-id", xy=[150,200])
trace_multilayer_net(job_id="scan-id", source="T1.A", target="L4.1")
review_multilayer_link(job_id="scan-id", link_id="V1.1", decision="accepted",
                       expected_revision=0, note="Checked both layers")
get_multilayer_scan(job_id="scan-id", section="nets", reviewed_only=True)
create_net_study(name="Interconnects", job_id="scan-id")
```

Other sections are components, devices and history. Use offset and limit for paging.
Review requires the current revision. Reload after a conflict or decision. The path
and preview tools also accept reviewed_only. For a side-by-side check over MCP,
request a preview of each layer with the same link ID and window.

### Align layers and inspect check errors

Back up your project. Select a reference image and open **Layers → Precision stacking…**.
Choose two to six layers including the reference, e.g. Poly, M1, M2 and M3.
**Calculate stack** creates a saved proposal. The main overlay keeps using the
previous selection until you explicitly **Activate selected run**.

- Each fresh run starts from manual stack landmarks or saved pairs, with an identity
  fallback. A coarse image comparison estimates translation and, when supported,
  rotation and scale. The solver uses subpixel patch matches and compact candidate
  contact or via centres. All supported pairs participate in a joint affine fit.
- About one in four distinct automatic locations per pair and the manual check
  landmarks are held out of the final fit. The solver compares the global solution
  with a smooth, bounded displacement grid. It selects the local model only if
  held-out RMS improves and per-layer P95 is stable. Set **Local limit** to zero
  to evaluate the affine solution alone. No source pixels are changed.
- Compare the red reference with the cyan overlay. Zoom and pan are linked.
  **Check error map** shows the worst measured check in each bin across pairs
  involving the selected layer. Slate means unmeasured. Use the same colour scale
  before and after. Double-click a row to inspect the corresponding native crop.
- The check limit defaults to 2.5 reference pixels for P95 and 60% of that limit
  for the median. Activation requires a connected graph of spatially distributed
  matches and at least three checks per participating pair and per layer.
  Since 1.20.1, the tolerance and regression checks also apply separately to
  every used pair. Hover over the summary to see pair P95 values. A weak,
  contradictory edge can be dropped on training evidence alone when a stronger
  path exists. The report lists these edges under `discarded_pairs`. Review
  existing runs with `get_precision_stack` for current pair checks.
  A conflicting manual point,
  excessive error or substantial regression blocks activation. Held-out matches
  can share texture and the coarse initialization. They help compare proposals,
  but cannot establish absolute physical accuracy or electrical connectivity.
- To refine a run, exclude specific automatic fit rows and recalculate. The fork
  preserves the check set. Alternatively add fit or check landmarks in **Layer
  stack and cell library**, then run again. For local detail, zoom in on the
  reference in the main viewer and tick **Sample visible area more densely**.
  The rest of the chip remains part of the fit.
- One active run per project governs pairs of participating layers in the main
  overlay, stack crops, cell searches, family analysis, registered Active inputs
  and via suggestions. Explicit regional alignments and same-grid inputs retain
  their own semantics. Existing results keep their original coordinates. Rerun
  affected analyses after switching registration. Changes to image stamps,
  alignment records or landmarks invalidate a proposal. **Return to manual stack**
  clears the selection. Prior proposals and manual transforms are retained.
- For large mosaics use uncompressed memory-mappable TIFFs. The worker samples
  bounded windows, checkpoints each row and supports pause and resume. If global
  initialization is unreliable, first add distributed landmarks on adjacent layers.

#### MCP workflow for 1.20

1. Call `start_precision_stack` with `reference="Poly"` and `layers=["M1","M2","M3"]`.
   Optional `focus` is a reference rectangle [x, y, width, height].
2. Poll `get_analysis_job`. Inspect the saved proposal with `get_precision_stack`
   and `get_precision_preview`. Request role `fit` to choose automatic IDs for
   `refit_precision_stack`. Every refit creates its own job.
3. Call `select_precision_stack` with the reviewed job ID and the current
   `selection.revision` as `expected_revision`. Pass an empty job ID to clear.
   Inspect with `map_stack_point`, `preview_stack` or `compare_layer_region`.
   `get_layer_alignment` continues to read the editable manual pair.

**Geometry for JSON consumers.** Coordinates are pixel edges. The reference
model is identity. For a common reference point r, the source coordinate is
the inverse affine matrix applied to r plus its bilinearly interpolated
displacement vector, i.e. `inv(A) @ (r + field(r))` in homogeneous coordinates.
Grid rows run along Y and columns along X. Boundary values extend constantly.
Use the full precision model whenever present. A 3×3 matrix alone omits local
corrections.

### Compare competing netlists

Back up the project before upgrading. Existing 1.18 Active scans remain usable.
Choose **Analysis → Net variants and hypotheses…** or **Net variants…** in the
Active scanner. Select a saved region, give the study a name and click **Create A / B**.
Alternatively pick **Accepted traces and vias**. The first reconstruction establishes
the baseline for the accepted graph's persistent IDs. Older changes cannot be recovered.

- A uses the proposed image links and the first contact assignment, or the accepted
  links when starting from the manual graph. B opens those links and leaves contacts
  unassigned. Both are starting points. A study never writes links to the accepted graph.
- Each scan device has a gate G and two unnamed banks A and B. Rejected transistors
  and transistors on rejected OD regions are omitted. Four-connected components of
  Poly and of Active with Poly removed yield possible shared gates and diffusion.
  A tree of local links represents each group. Samples touching only at a corner
  stay separate. Compact spots are tentative contacts. A nearby bank is a choice,
  not proof of electrical continuity.
- Select a question and an answer. Enter a reason and use **Save revision** or
  **Fork variant…**. To isolate one uncertainty, fork A and change a single link.
  Use **Add question…** for another terminal pair or an output polarity. A/B,
  contact, polarity and device-type choices remain independent hypotheses.
- **Record observation** evaluates an independently checked result against all models.
  A contrary result or a second path across an asserted separation flags a conflict.
  Open choices stay open. To withdraw a result, select **Withdraw observation** and
  explain why. Earlier observations and revisions remain in the project.
- **Best inspection site** zooms to a question with the largest predicted information
  gain. An unmarked grayscale view is available for comparison. Markers are guides
  to source coordinates. A cross-layer link is shown in its first terminal's layer.
  The score uses the entropy in bits of distinct, explicit predictions, multiplied
  by their coverage among non-conflicting models, each weighted equally. A zero
  score cannot separate the remaining models. Scores are not accuracy estimates.
- **Netlist and revisions** shows terminals, device hypotheses and checks. Export
  a single netlist or the comparison as JSON. Explicit historical revisions use
  the question and observation set at the time of saving. The latest view applies
  current evidence. A changed input or candidate review marks the study stale.
  Start a new study for the changed data. No electrical simulation runs in 1.19.

**Identity and scope.** The accepted graph keeps project-local IDs like net_0001.
An unrelated insertion or removal cannot renumber other nets. Upon merging, the
oldest participating anchor survives. The history records absorbed IDs, predecessors,
successors and revision numbers. Splitting a group restores former anchors when
possible and assigns fresh IDs to new fragments. The GUI checkpoints membership
changes. list_reconstructed_nets also checkpoints older databases or external edits.
Clearing annotations removes studies and identity history after the normal backup.
Within a study use the study ID plus the terminal or net ID. A model net retains its
anchor and lists aliases on merge. The same T1.A in another scan is a different sample.

#### MCP workflow for 1.19

Use the IDs, choices and revisions returned by the tools. Arguments below illustrate
a study where the first differing question is a diffusion link.

```python
create_net_study(name="Cell comparison", job_id="active-job-id", index=0)
list_net_studies()
get_net_study(study_id="study-id", section="questions")
compare_net_variants(study_id="study-id")
get_net_variant_preview(study_id="study-id", question_id="Q1", mode="plain")
save_net_variant(study_id="study-id", variant_id="variant-A-id", expected_revision=1,
                 changes={"Q1":"apart"}, fork_name="C", note="Check a single break")
add_net_question(study_id="study-id", expected_revision=1, kind="polarity",
                 terminals=["T1.B"], note="Check output polarity")
record_net_observation(study_id="study-id", expected_revision=2, question_id="Q1",
                       answer="join", note="Independent image shows continuous diffusion")
get_net_variant(study_id="study-id", variant_id="variant-A-id", section="devices")
get_net_history(net_id="net_0001")
```

Omit job_id for a study of the accepted graph. Up to 32 models can coexist per study.
Compare selected models by passing variant_ids in the desired order. Merges and splits
refer to the first model. A study revision protects shared questions and observations.
Saving or forking requires the current variant revision. An empty answer reopens a
model choice or withdraws an observation. Include a reason. Results are paged by offset
and limit. A study supports up to 8192 terminals and 12000 structural questions.

### Detect Active regions and transistor candidates

1. Select the Poly layer, zoom to a cell and open **Analysis → Active and transistor scanner…**.
   Use the visible region or enter a source rectangle. The default crop is centered when
   the view exceeds 1536 px. Include some space beyond both ends of each possible gate.
2. Keep **Infer from Poly** to work with a grayscale image alone. Alternatively, supply
   a separate Active mask. Contact and N-well masks are optional. Register these with
   the stack editor first. Check **Already on identical pixel grids** only for masks
   with the same dimensions, orientation, origin and scale as Poly. This ignores
   the saved alignment. An ordinary metal image is not a contact mask.
3. **Run detection** queues a project job. A finished cell comparison can replace
   the crop. Select a median built with Poly as source and reference and the first
   cell in R0 orientation. Coordinates refer to that first cell. Where the family
   lacks a strict majority of valid samples, the scanner uses the first cell's original
   intensities. The exported median_valid plane identifies which pixels used the median.
4. Inspect the OD field and compare it with Poly. Toggle green OD, blue Poly, red gates,
   yellow contact hints and violet well regions. Select a candidate in the image or list.
   **Zoom to selection** shows the two proposed banks A and B. **Export region…** saves
   a JSON report, a PNG of the complete overlay or an NPZ with masks, the native-scale
   OD field, display planes and JSON. Open NPZ with allow_pickle=False.
5. **Save selected evidence** adds an undoable region in **Research evidence**.
   Confirmation or rejection requires a note. The initial result stays available
   alongside the latest review. Neither operation creates a device or changes a net.
   Reopen stored detections from the scanner or **Cell scanner and background jobs…**.
   If a source or its registration changes, rescan before making a new review.

**How to interpret results.** The detector estimates narrow Poly lines from contrast
against two flanks. It suppresses compact intensity outliers and estimates a broader
field from neighboring samples outside lines and spots. It splits that field in
native units and filters regions by size. With two similarly sized modes the default
follows the Poly polarity and emits a warning. Compare bright and dark when uncertain.
The flank offset (default 22 px) should reach the background on each side of a line.
The default minimum area scales with its square. Set explicit levels in native units
if automatic contrast fails. Missing levels select automatic thresholds.

A gate needs an elongated through-crossing, continuation beyond both ends and two
separate bands of diffusion alongside it. The current detector considers horizontal
and vertical runs. Cropped, oblique, bent or very short structures can be missed.
Bank support is the fraction of side samples on that Active region. It is not a
probability. Width and length estimate the span and average thickness of an image
overlap in pixels. Nearby compact spots can also be imaging artifacts. Well regions
come only from the optional well mask. A single gray image can confuse illumination,
wells and diffusion. No transistor polarity, terminal role or connectivity is inferred.

#### Active scanner over MCP

The scanner uses the 1.17 project queue. Supply 1–256 Poly rectangles of 8–1536 px
per side (up to 64 million pixels total) or one completed family job. A checkpoint
is committed after each rectangle. The desktop numbers regions from 1, MCP from 0.
Coordinates use original Poly pixel edges. Each center is offset by half a pixel
from its array index. Candidate IDs are local to the job and region. Overlapping
regions may report the same structure twice.

```python
start_active_scan(layer="Poly", rois=[[100,100,320,640]], pitch=22)
start_active_scan(layer="Poly", family_job_id="family-job-id", active_polarity="bright")
get_analysis_job(job_id="active-job-id")
get_active_preview(job_id="active-job-id", index=0, mode="comparison")
list_active_candidates(job_id="active-job-id", index=0, kind="transistor", include_outlines=True)
review_active_candidate(job_id="active-job-id", index=0, candidate_id="T1", status="candidate")
```

For separate masks pass active_layer, contact_layer and/or well_layer. To update a
saved proposal use its current review.revision as expected_revision. Provide a note
for confirmed or rejected decisions. List jobs with list_analysis_jobs(kind="active").
The older **Devices → Detect MOS candidates** action remains available for simple
binary-mask overlaps.

### Inspect a cell family

1. Open a trusted project in **SiliconRE**. In **Layers → Layer stack and cell library**,
   align the source layers and save a template. Exclude unrelated metal and variable
   features from matching. Templates can span 4–1024 pixels per side. Re-save older
   templates from 16-bit sources to capture their full depth.
2. In **Analysis → Cell scanner and background jobs…**, choose a template, select the
   reference area or the entire layer, and choose **Queue cell search**. A search
   finds instances of a known template in four orientations. Review hits in the
   existing cell library. Rejected hits do not enter new family measurements.
3. Pick a finished search. Choose the measurement layer (e.g. Poly) and optional
   overlay (e.g. M1). **Queue family analysis** uses the template plus the top eligible
   hits. Limit the group to confirmed hits if required. The maximum is 64 windows
   and 12 million input pixels per family, excluding the optional overlay.
4. Open the finished comparison. Click to inspect an aligned pixel in all six views.
   Wheel zoom and dragging are synchronized. Inspect the raw display, stretch, median,
   absolute deviation from the median, transition markers and registered red/cyan pair.
   Without an overlay the sixth view shows median absolute deviation (MAD).
   **Export measurements** writes a NumPy archive with quantitative maps, validity,
   support counts and JSON measurement metadata. Read it with allow_pickle=False.

The scanner measures in source grayscale units. Registered non-integral points use
bilinear interpolation. Use the source coordinates to inspect exact original pixels.
The pitch controls local contrast and profile spacing. A positive mask level excludes
bright pixels at or above that value. A positive margin adds a halo, defaulting to
saturated pixels if no level is given. Template exclusion masks also apply.
Optional refinement searches a bounded integer offset up to 16 pixels against the first
window. Uncovered borders remain invalid. Seven display mappings leave measurement
values unchanged. The mean, median, MAD, support, fine and broad maps share the
same grid. Quantitative summaries require more than half of the inputs at each pixel.

Five parallel profiles and a displaced control rank up to 16 transitions. Green
indicates repeated contrast on at least 75% of the members and a valid, less
consistent offset control. The family includes its own members when calculating
correlations. These checks guide visual inspection. They do not prove active regions,
doping, transistor identity, electrical continuity or an independent validation rate.

### MCP examples

Use get_active_project() first and check server_version, project and layers.
The following examples use illustrative IDs and pixel coordinates.

```python
scan_cell_families(template_ids=["template-id"], threshold=0.85)
get_analysis_job(job_id="scan-job-id")
build_cell_consensus(search_id="search-id", layer="Poly", overlay="M1",
                     limit=24, pitch=22, refine_px=3, margin=2)
get_analysis_preview(job_id="family-job-id", index=0, statistic="median", mode="linear")
get_consensus_values(job_id="family-job-id", x=8, y=12, width=3)
get_open_questions(job_id="family-job-id", index=0)
start_analysis_job(kind="histogram", layer="Poly",
                   rois=[[80,100,128,128],[500,100,128,128]], bins=256)
get_analysis_histogram(job_id="batch-job-id", index=1)
list_analysis_jobs()
get_analysis_coverage()
pause_analysis(job_id="job-id")
resume_analysis(job_id="job-id")
cancel_analysis(job_id="job-id")
```

For preselected windows use start_analysis_job(kind="consensus", layer="Poly",
rois=[[0,0,96,128],[320,0,96,128]], orientations=["R0","auto"], refine_px=4).
Explicit windows can be 4–1536 px per side. The first orientation must be explicit.
R0, MX, MY, R180, R90, R270, D and AD describe the transform from the input crop
to the canonical grid. D and AD reflect across the diagonals. Auto compares the
shape-compatible orientations against the first member and rejects ambiguous matches.
Histogram rectangles use native source pixels. Search and family rectangles use the
reference grid. Coverage reports tile counts per search and review statuses separately.
Overlapping scans must not be added together to infer functional chip coverage.

### Persistence and interruptions

The project database stores job status, results and compressed local measurement
windows. Allow space for them and back up the project before upgrading. Existing
sources stay unchanged. One local worker per project processes the queued jobs.
The project lock releases when a process exits. No Windows service is installed.

**On Windows, keep the same project open in a separately started SiliconRE desktop
or run SiliconRE-Worker.cmd** from the MCP directory with the desired project folder.
Some stdio clients terminate their whole process tree on disconnect. The independent
monitor picks up interrupted work. Otherwise reopen the project or use resume_analysis.
Use the same allowed source roots for the monitor when using custom tile folders.
A paused job stays paused until resumed. A completed job remains available after
restart. Searches commit each tile, histograms each ROI, and family jobs each window
before the final reduction. Mosaic assembly starts again from the original tiles
after interruption. Check available disk space and unpublished staging directories
after a forced termination. Changed sources or registrations can require a new job.

## MCP project lifecycle and background stitching

The stdio server can now start without an existing project. Check
`get_active_project()` first; it reports the active path, layer names, server
version and allowed project/source roots. Then use `create_project(name,
parent="", activate=true)`, `open_project(path)` and `list_projects(root,
offset,limit)`. Create always requires a fresh directory, and initializes
the same SQLite schema as the desktop GUI. Open validates the database
read-only. A running tool pins its original project even if another project
is selected during the call.

Default project root: `~/Documents/SiliconRE`. Override with
`SILICONRE_PROJECT_ROOTS` (path-list, semicolon on Windows). The default
source root includes `~/Downloads/bildlayer` and permitted project roots;
set `SILICONRE_SOURCE_ROOTS` for a narrower or redirected source location.
The legacy `SILICONRE_PROJECT` existing-project setting still works unless
explicit project roots disallow it. With no explicit startup project the
last chosen project is remembered under the default root. The GUI has its
own active-project selection; open or refresh the project there after MCP edits.

Use `inspect_image_folder(folder,offset,limit)` to check original file counts,
tile naming, duplicate positions and paginated native metadata before importing.

For long imports, queue `start_stitch_job(folder,layer_name,overlap_percent)`,
then poll `get_stitch_progress(job_id)`. Queue up to 32 jobs; the single worker
preserves the captured project and native mosaic dtype. The synchronous
`import_tile_grid` remains available, and both endpoints validate source roots.
`list_stitch_jobs` lists saved jobs in the current project. Use
`cancel_stitch_job(job_id)` to stop before publication. After reconnect, select
the original project to see its jobs. See the monitoring instructions above.

The project/source root checks are operation guards, not an OS sandbox.
Use only trusted project databases. Local stdio alone is not a ChatGPT
connection. Set up an authorized MCP client or secure tunnel separately.
See `docs/MCP-Setup-DE.txt` for Windows reinstallation steps.

## Native intensity analysis (8/16-bit)

Start a fresh project from original acquisition tiles rather than an older 8-bit
mosaic. The native intensity pipeline is intentionally separate from display
previews and electrical interpretation. A TIFF/PNG with only 8-bit data does not
gain new information by converting to 16-bit.

### Desktop

Select a layer and choose **Analysis → Native intensity analysis...**. The dialog
starts with a source-pixel ROI around the main viewer center (up to 1024 × 1024).
Adjust X/Y/width/height and select Read native ROI (up to 1536 × 1536). Inspect
actual depth, min/max/mean/std, native histogram and centerline profile. Black
and white points are native DN, Auto stretch selects ROI p1/p99, gamma > 1
brightens, CLAHE is optional and runs before display quantization, and false
color is available. The clipping counts identify values beyond the window.
Apply fixed window to main layer applies a single window/gamma/false-color
mapping across the tiles, without local CLAHE seams. Restore main layer display
removes this transient setting. Neither action modifies source bytes.

Use **Save ROI polygon as candidate** to store a tentative well, active, gate or
contrast outline in the separate Research evidence overlay. Well/active/gate
candidates are blue/green/purple; the record is reversible and remains candidate
until manual review. A gray-level boundary alone is not proof of doping, layer
identity, or a physical/electrical connection.

### MCP native intensity tools

| Tool | Purpose |
| --- | --- |
| `get_image_metadata(layer)` | native depth, channel count, size, measurement convention |
| `get_pixel_values(layer,x,y,width,height)` | exact gray values, at most 4096 pixels |
| `get_region_statistics(layer,x,y,width,height)` | min/max, mean, standard deviation, percentiles |
| `get_histogram(layer,x,y,width,height,bins,start_bin,limit)` | exact integer bins, paginated (65536 bins for 16-bit) |
| `get_intensity_profile(layer,x1,y1,x2,y2,samples)` | native sample values and source coordinates |
| `compare_regions(layer,first,second)` | compare two native source ROIs ([x,y,width,height]) |
| `get_processed_image(layer,x,y,width,height,black,white,gamma,auto,clahe_clip,false_color)` | bounded PNG preview and settings/metadata |
| `save_intensity_candidate(layer,points,structure,note,display_settings)` | write a provisional polygon to shared research evidence |

Example: a 16-bit layer with a weak signal near 32000 can be examined with
`get_processed_image` using black=31990, white=32040, gamma=1; measure the same
ROI with `get_region_statistics` or `get_pixel_values`. Rendering is 8-bit; raw
measurements are native uint8/uint16. The processed image endpoint is stateless,
has a 1536-pixel side cap, and never modifies the GUI state or source. Numeric
ROIs are capped at four million source pixels; exact histogram pages contain
at most 1024 bins. Image coordinates use pixel indices (X right, Y down).
Read-only operations never migrate project databases.

### Preservation and limitations

- Tile-grid stitching writes grayscale uint16 BigTIFF directly for uint16 input;
  mixed-depth tiles are rejected, and disk-space checks include bytes per pixel.
  Registration uses float32 for high-depth grayscale, including seam refinement.
  Integer-origin mosaic pixels remain exact; subpixel moves interpolate.
  Missing grid cells are gray placeholders, not actual acquisition observations.
- OpenCV's alternate automatic image matching (Stitcher) is 8-bit only and now
  rejects high-depth originals instead of silently reducing them. Use the
  tile-grid workflows for 16-bit acquisition tiles.
- Original tiles are never modified. Existing 8-bit mosaics cannot recover
  discarded intensity; rebuild from the original files.
- Native analysis supports unsigned 8/16-bit grayscale TIFF/PNG and supported
  RGB(A) sources as rounded grayscale luminance, not raw channel measurements.
  Large images require an uncompressed memory-mappable TIFF; compressed inputs
  have a bounded decode limit. CLAHE is a local visual enhancement, not a
  quantitative measurement. Legacy trace and MOS thresholds use native DN (zero requests Otsu).
  Trace and MOS operations produce binary masks after thresholding. Via detection
  uses closed contours on 16-bit inputs and circle voting on 8-bit inputs.
- The Active scanner stores image proposals separately from manual reviews.
  Use independent evidence before assigning a physical interpretation.

## Second-pass tile stitching

After grid stitching, open **Layers → Tile seams and mosaic versions**. Choose
the layer and **Start flagged seams**, or select a manifest edge by its
zero-based index. **Measure / resume** saves each seam separately. A stopped
run can be resumed after reopening the project. **Solve and validate** fits a
single arrangement for the whole grid. **Compare before / after** overlays
the two original tiles in red and cyan at a held-out location. **Save new
layer** writes a separate BigTIFF and its placement/provenance manifest.

The second pass searches nine bands along an overlap. Six fit bands and three
check bands are kept separate. The previously fitted positions and, where
available and substantially different, acquisition-stage positions seed the
search. Distinct textured patches vote on a subpixel translation. The new manifest
retains diagnostics and flags for unresolved seams. A correction classified as
improved must reduce the median independent position error by at least 0.5 px
after the global fit and satisfy the correlation and held-out agreement
checks. Changes to previously trusted relative placements are capped at 2 px.
These diagnostics measure image registration. Individual contours and
electrical continuity need their own review. Refined versions use bilinear
sampling for fractional tile translations and keep the original images intact.

MCP supports the same workflow through `import_tile_grid`,
`start_seam_refinement`, `advance_seam_refinement`, `solve_stitch_layout`,
`list_stitch_runs`, `list_stitch_seams`, `compare_stitch_seam`, and
`publish_stitch_version`. Job mutations take the latest expected revision.
Import and publication return when the files are complete. Allow a longer
client timeout for multi-gigabyte mosaics. All source and output paths are
local to the machine running the stdio server.

## Stack anchors and standard-cell library

Open **Layers → Layer stack and cell library**. Choose a reference layer and
select the layers to preview on its grid. Each layer has its own opacity
slider. **Stack settings** selects similarity (two or more fit pairs) or
affine (three non-collinear fit pairs), and optional X/Y calibration in
µm per reference pixel. A suitable original FEI tile can supply that calibration.

1. **Add anchor** opens two independent source views. Pick the same landmark
   on both layers, label it and choose **fit** or **check**. Save additional
   check landmarks away from the fit pairs. Select an anchor and use **Go to /
   edit both endpoints** to inspect or disable it. Grid mosaics retain the
   source tile and within-tile position across changes to the stitching.
   The stack composes the shortest available fitted path to the reference.
   Existing pair alignments support older projects. Regional research fits
   keep their original, bounded scope. Preview metadata lists each path
   and the measured check errors nearest the requested crop.
2. Zoom to a cell in the main viewer. **Draw cell and pins** lets you click
   two corners in the registered view, place named pins on individual layers
   and exclude external routing by drawing mask rectangles. The native
   template is 4–1024 pixels per side. Use a neutral name for an unknown cell.
   A typed template requires its expected pins and a function evidence note.
3. **Search visible area** or **Search whole layer** checks the original,
   both mirrored and 180° orientations with equal-weight, masked per-layer
   normalized correlation. The template's own footprint is excluded.
   Each tile commits its matches and progress together. Pause, close or reopen
   the project and resume the saved search. A changed input image, template
   or transform invalidates the search. **Compare layers / review pins**
   displays both patches and projected pins. Confirmed typed instances can
   optionally be linked to accepted trace IDs for the existing logic analysis.
   Correlation ranks image motifs; electrical identification requires
   independent evidence.

The local stdio MCP server uses the same database and coordinate convention
(original reference pixel edges, X right, Y down). Start with
`get_project_state`. Use `configure_stack`, `upsert_stack_anchor`,
`get_stack_anchor_detail` and `preview_stack` for alignment. Then call
`save_cell_template`, `find_cell_instances` and `advance_cell_search`;
pass the returned revision on each step. A batch advances up to 16 tiles.
`list_cell_instances` paginates results, `get_cell_comparison` returns the
oriented template and matching image for every layer, and
`review_cell_instance` saves a guarded review. GUI **Refresh from project**
reloads changes from other clients. Search, template and review writes use
SQLite transactions. Install both updated portable executables and restart
the MCP client connection to discover the new tools.

## MCP global alignment writes

Alongside the shared research tools for points, actual trace paths, contacts,
regions and local similarity/affine registrations, MCP can now write the GUI's
global layer alignment directly:

* `set_global_alignment(base_layer, overlay_layer, dx, dy, rotation_deg, scale,
  expected_matrix, note)` saves an overlay-to-base similarity transform.
  Rotation is clockwise in degrees around overlay (0,0); scale/rotation precede
  translation. All coordinates use original image pixels.
* `fit_global_alignment(base_layer, overlay_layer, reference_points,
  expected_matrix, note)` fits and saves from original source/target reference
  pairs. `check:true` pairs are held out and reported separately from training
  residuals. The reference pairs are retained in the edit history.
* `propose_global_translation` estimates translation from bounded previews.
* `propose_local_translation` estimates residual translation in a bounded crop,
  using the global alignment or an explicitly supplied regional `alignment_id`.
  It returns a corrected matrix without saving. Use `save_regional_alignment`
  for a correction that should apply only to that region.
* `list_global_alignment_history` and `undo_global_alignment(expected_seq)` expose
  a separate global edit history. Undo checks that the transform has not changed
  in the GUI, and restores any prior direct/reverse entries.

Before changing an existing global alignment, call `get_layer_alignment` and
pass its `source_to_base` as `expected_matrix`. Omit it only for an unaligned pair.
Stale writes fail. Each global write/undo reserves the SQLite writer and creates
a consistent full database snapshot in `annotation_backups/` before committing.
History and backups are retained; no global redo tool is provided. Reapply a
previous matrix explicitly if needed. The independent research undo/redo history
continues to handle evidence and regional registrations.

This supports a self-directed workflow: inspect overview/detail crops, select
reference pairs, fit a coarse global transform, check distant regions, refine
individual regions, save actual trace paths and cross-layer contact evidence,
then review the contact details. Image correlation across different SEM materials
can fail: responses and residuals are diagnostics, not proof of connectivity.
Source images remain unchanged. Updating the EXE requires restarting the MCP
server and reconnecting the client to refresh its available tools.

## v0.1
- PySide6 desktop viewer with mouse-wheel zoom, drag pan, and fit-to-view
- Import SEM PNG/JPEG/TIFF images as named layers
- SQLite project metadata and point annotations
- Local read-only MCP server exposing layers and annotations

## Run (Windows, no virtual environment required)

Install Python 3.12+, then run from the repository root:

```powershell
py -m pip install -r requirements.txt
py siliconre/app.py
```

Create a project in an empty folder, import SEM images and select a layer.

## MCP

Set `SILICONRE_PROJECT` to the folder containing `project.sqlite3`. Configure your MCP client to launch `py siliconre/mcp_server.py` over stdio. The server provides both read and write tools for the selected project.

## Original v0.1 limitations (historical)

At v0.1 the prototype had not yet been tested on Windows. The viewer renders visible 512px tiles with a bounded cache; Pillow may still decode full compressed TIFF images internally. Multiresolution pyramids remain planned. Images are referenced by absolute paths. Layer alignment, segmentation, via detection, transistor recognition and netlist extraction are not yet implemented.

## Layer overlay and alignment
Select a base layer, click **Overlay layer**, and choose another layer. Adjust transparency with the right-hand slider. Click **Align overlay (dx,dy)** to set and persist a translation in pixel coordinates. This is manual translation only, not automatic feature registration, rotation, or affine correction.

## Experimental auto-registration
Choose a base layer and an overlay, then click **Auto-align overlay**. OpenCV phase correlation estimates a translation only, using previews. The images must have identical dimensions, orientation, and scale. Inspect results manually; repeating chip patterns can yield incorrect offsets. A weak response is rejected.

## TIFF pyramids
**Build TIFF pyramid** writes a tiled, multiresolution TIFF using optional `pyvips` and a separately installed Windows libvips runtime. The source is not overwritten. Pyramid generation currently runs synchronously and may freeze the UI for large files. The viewer now selects a reduced-resolution TIFF frame when Pillow exposes pyramid levels as frames. Some TIFF pyramids store reduced levels in SubIFDs that Pillow does not expose as frames; these still fall back to full-resolution tile crops. For reliable large-file random access, a libvips-backed reader is planned.

Install optional support with `py -m pip install pyvips` and install libvips for Windows.


## Multiresolution viewer (experimental)
The renderer chooses a TIFF frame based on the current display scale and uses a bounded tile cache. Import a generated pyramidal TIFF as a new layer to try it. Zooming selects among available frame resolutions; original image coordinates remain unchanged. This has not yet been validated against representative SEM TIFFs or tested on Windows.

## Windows executable (CI)
GitHub Actions workflow `SiliconRE Windows build` compiles the sources and builds a portable PyInstaller onedir ZIP artifact. Run it via **Actions  SiliconRE Windows build  Run workflow** on the feature branch. The workflow does not publish a GitHub Release automatically. The resulting ZIP is a CI artifact, not yet a tested release.

## Optional libvips reader
TIFFs preferentially use `pyvips` for random-access tile reads when both the Python binding and native libvips are installed; otherwise the Pillow reader is used. Install `pyvips` and a compatible Windows libvips runtime separately. The CI-built EXE currently does **not** bundle the native libvips DLLs, so its TIFF handling falls back to Pillow. Pyramid SubIFD compatibility and 16-bit contrast fidelity need validation with representative SEM images.

## Publishing a prerelease
From **Actions  SiliconRE Windows build and release  Run workflow**, choose `feature/siliconre-v0.1`, check `publish_release`, and enter `v0.2.0`. After a successful build, GitHub CLI creates a prerelease tagged at that exact commit and uploads `SiliconRE-Windows-x64.zip`. Ordinary pushes only build and upload an Actions artifact; they do not publish releases. To publish another version, choose a new unused tag.

## v0.2 experimental trace candidates
The **Detect trace candidates** toolbar action segments the currently visible region using Otsu or a manually selected grayscale threshold, a small morphological opening, and connected-component analysis. Results can be exported to JSON with bounding boxes and centroids. Limitations: foreground polarity is currently bright-on-dark, results are unverified visual candidates (not nets), and the processing path uses Pillow and may decode large TIFFs. Zoom into a region under 12 MP before running. No automatic electrical net tracing or transistor recognition is claimed.

## v0.2 candidate review
After **Detect trace candidates**, bounding boxes appear directly over the SEM layer: cyan = candidate, green = accepted, red = rejected. Select one or more boxes and use **Accept selected**, **Reject selected**, or **Delete selected**. Drag a box to correct its position; its position and review state are saved to SQLite and restored on reopening the layer. This is bounding-box editing only; resizing, contour editing, verified electrical connectivity, and automated net tracing remain future work.

## v0.2 release
In GitHub Actions run **SiliconRE Windows build and release** on `feature/siliconre-v0.1` with `publish_release=true` and `version=v0.2.0`. The workflow publishes a prerelease only if the Windows build succeeds. Confirm the build result and ZIP before relying on the release.

## v0.3 candidate editing and automatic release
Select one rectangle and choose **Resize selected** to enter width and height. **Export candidates CSV** writes all candidate boxes and review statuses for the current layer with UTF-8 BOM for Excel compatibility.

On a successful push build of the feature branch, the workflow attempts to create prerelease `v0.3.0` with the Windows ZIP. If the tag/release already exists, the workflow skips publishing rather than overwriting it. Future versions should update the release tag in the workflow or use the manual dispatch input. GitHub Actions results and the resulting release must still be verified.

## Standalone Windows MCP server (v0.3.1)
The Windows CI builds `SiliconRE-MCP-Windows-x64.zip` alongside the GUI ZIP. Unpack the MCP ZIP and configure your MCP client to launch `SiliconRE-MCP.exe` from its unpacked directory with the environment variable `SILICONRE_PROJECT` set to the absolute path of an existing SiliconRE project folder containing `project.sqlite3`. The server uses stdio; it does not expose a network port.

Read-only MCP tools: `list_layers()`, `list_annotations(layer)`, `list_trace_candidates(layer, status="")`. The status filter accepts `candidate`, `accepted`, `rejected`, or an empty string for all. Native Windows packaging must be verified from the GitHub Actions run before use.

## v0.4 manual connectivity graph
Accept at least two candidates in a layer, Ctrl+click to select both and choose **Connect selected**. A magenta line represents an explicitly asserted visual connection, not verified electrical continuity. **Remove selected links** deletes the selected pair's link. Links are stored in SQLite and restored when switching layers. **Export manual nets JSON** exports links and transitive connected groups of accepted candidate IDs. Deleting a candidate removes its links. This version does not automatically detect vias, join connections across layers, trace actual contours, or infer circuit nets.

MCP adds `list_manual_links(layer)` and `list_manual_net_groups(layer)` as read-only tools. The Windows build runs SQLite graph regression tests before creating the GUI and MCP executables. The feature branch push attempts an automatic `v0.4.0` prerelease, subject to successful CI and GitHub permissions.

## v0.5 via-like feature proposals
With a layer open, zoom into a region below 12 megapixels and choose **Detect via candidates**. OpenCV's Hough circle detector proposes round features. Yellow rings are unreviewed, green rings accepted, red rings rejected. Use **Review nearest via** (a candidate selection dialog; not spatial nearest-neighbor selection) to change the review status, and **Export vias JSON** to save positions and radii. The proposals persist in SQLite. MCP adds `list_via_candidates(layer, status="")`.

This is experimental 2D circular feature detection, **not** confirmed via recognition, multilayer electrical connectivity, or transistor identification. Repeated scans may create duplicate proposals; image contrast and radius settings strongly affect results. v0.5.0 release is attempted by GitHub Actions on branch push after tests/build; inspect CI and Releases for confirmation.

## v0.5 completed: multilayer net reconstruction and structural HDL
The GUI now supports **Associate via to trace** (accepted objects in the same layer), **Connect vias across layers** (two accepted vias on distinct layers), and **Suggest aligned via pairs** (geometric proposals using saved translation alignment and a pixel tolerance, with explicit human confirmation). Only confirmed manual links become graph edges. **Export reconstructed nets** supports JSON (`.json`), structural Verilog (`.v`) and structural VHDL (`.vhd`). The HDL defines one signal per connected group, with **no inferred gates, transistors, ports, logic equations or electrical verification**. It is an intermediate connectivity representation, not a functional reverse-engineered IC design. Existing v0.4 manual trace links contribute to the same graph. Unaccepted/rejected elements do not participate.

MCP adds `list_reconstructed_nets()`, `get_structural_hdl(language="verilog")` and `suggest_cross_layer_vias(base_layer,overlay_layer,tolerance_px=10.0)`. The SQLite schema is extended non-destructively with via-to-trace and cross-layer via link tables. Regression tests cover cross-layer grouping, invalid links, alignment geometry and HDL output.

**Known limitations:** Via detection is based on circles and may miss noncircular contacts. Alignment currently handles translation only, not rotation, distortion or scale. Proximity is only a suggestion, never electrical evidence. No gate/transistor identification or transistor-level Verilog/VHDL reconstruction is implemented.

## v1.0 milestone: manual MOS-level circuit reconstruction
The v1.0 GUI adds **Add MOS transistor**, **Delete MOS transistor**, and **Export transistor netlist**. Select a layer and assign a unique transistor name, NMOS/PMOS type, and accepted trace IDs for gate, drain, source, and optional bulk. The device annotation is placed at the current viewport center; automatic transistor recognition is **not implemented**. A device can be removed and recreated to correct terminals.

The shared reconstructed connectivity graph resolves trace IDs to net names. **Export reconstructed nets** now includes manually annotated MOS devices in JSON, Verilog primitive instances (`nmos`/`pmos`, with gate/drain/source and no bulk modeling) and VHDL component instances (black boxes requiring an external implementation). **Export transistor netlist** writes a SPICE `.cir` file with MOS terminal order drain, gate, source, bulk; devices lacking bulk mapping are commented out, and transistor models must be supplied externally. The MCP server exposes `list_annotated_transistors()` and `get_spice_netlist()`.

**Scope of the original v1.0 export.** Device type, location and terminal associations in this export come from manual annotations. VHDL black boxes require an implementation. The newer scanner and switch simulator produce hypotheses that require independent verification.

## v1.1 experimental automatic MOS crossing candidates
Choose an imported POLY mask layer, zoom into an ROI under 12 MP, then click **Detect MOS candidates** and select the ACTIVE mask layer. Both masks must already be aligned, in the same pixel coordinate system and at the same scale. Select bright or dark foreground polarity for each mask. Otsu thresholding produces binary masks; connected components of their intersection become orange, unverified MOS crossing candidates. **Review MOS candidate** changes the review state (green accepted, red rejected); **Export MOS candidates JSON** saves their geometry. The SQLite records are not automatically converted into MOS devices and cannot silently alter a reconstructed netlist. MCP adds `list_mos_crossing_candidates(poly_layer="",status="")`.

**Important:** Real SEM photos are not equivalent to extracted POLY and ACTIVE masks. This first detector requires clean masks and cannot infer which delayered image corresponds to which material. It does not yet identify source/drain, well doping, NMOS/PMOS type, transistor width/length, or circuit logic. Mask registration, false positives and non-Manhattan layouts require review. The Windows CI includes synthetic mask regression tests; release success requires GitHub Actions verification.

## v1.2 debug port evidence analyzer
**Analyze debug port clues** examines user-created marker labels for JTAG (IEEE 1149.1), SWD, compact JTAG (IEEE 1149.7), UART, SPI, I2C, SWIM, BDM and Nexus (IEEE-ISTO 5001). For each protocol, the analyzer lists matched/missing required signal names and candidate net associations where a marker falls inside an accepted trace box. It can export an evidence JSON report; MCP exposes `list_debug_port_hypotheses()`.

This is **label-based hypothesis generation**, not automatic TAP controller recognition or a confirmed electrical pinout. SPI, I2C and UART signals are not necessarily debug interfaces. The tool does not claim debug access is enabled or accessible, and performs no probing, bypass, or unlocking. The next research stage requires gate/flip-flop reconstruction and characteristic TAP finite-state-machine verification from an independently validated netlist.

## v1.3 sequential structure analyzer
**Annotate logic cell** records manually identified DFF, MUX2, AND2, OR2, XOR2, NOT, NAND2 and NOR2 gates and their accepted trace IDs. **Analyze sequential logic** groups DFFs by resolved clock net, searches direct Q-to-D chains as possible shift registers, and flags exactly four DFFs sharing a clock as possible state-register candidates. Exported JSON includes supporting cell names and nets; MCP provides `analyze_sequential_logic()`.

These are graph-level *structural hypotheses*, not an automatically recognized JTAG TAP or debug port. Four DFFs do not prove 16 reachable states, nor the IEEE 1149.1 transition function. Full TAP verification needs gate-level Boolean evaluation, TMS branching and IR/DR paths. Current detection requires human-identified cells and trace mappings; it does not extract flipflops from SEM images automatically.

## Batch SEM image import
Use **Add multiple SEM images** to select many files at once, or **Import image folder** to load all supported images in a directory. Folder import optionally includes subfolders. Supported extensions: PNG, JPEG, TIFF, BMP. The application derives layer names from filenames and automatically adds numeric suffixes to avoid overwriting existing layer names (case-insensitive). A confirmation dialog shows the planned image count. Image files are referenced by their original paths, not copied into the project; keep source files accessible.

## v1.4 automatic SEM mosaics (replaces individual image import)
Use **Stitch selected SEM images** or **Stitch SEM image folder**. Each batch produces exactly one stitched TIFF and one named layer. Files must depict overlapping areas of the **same physical delayering level** and be sufficiently textured for OpenCV's SCANS stitcher to register them. Output is saved under `project/stitched_layers/`; a `.sources.json` sidecar records original paths. Original files are not changed. Failed alignment stops the import without creating a layer; no blind tiling or fabricated positions. Image stitching is memory-intensive and currently capped at 24 megapixels per source and 120 megapixels per mosaic. The GUI operation is synchronous and may temporarily block interaction. Existing imported layers remain untouched. To combine existing layers, re-import their source images together into a new mosaic layer. Stitching is not suitable for distinct POLY/METAL/VIA levels: those should be separate layers aligned via overlay registration.

## v1.5 deterministic tile-grid stitching
When filenames follow `Tile_013-017-000000_0-000.s0001_e00.tif`, the first number is the row and the second the column. Increasing rows run down; increasing columns run right. Select **Tile grid (edge-to-edge, no overlap)** only for images that have already been cropped to meet exactly. Duplicate coordinates and different tile dimensions are rejected. Missing cells are reported and require confirmation. See the overlap-aware mode below for uncut SEM acquisitions.

## v1.6 large tile grids
Tile-grid mode now uses a disk-backed, uncompressed BigTIFF via tifffile.memmap rather than allocating the complete mosaic in RAM. The previous 120 MP guard is replaced with a 25-billion-pixel ceiling and a free-disk-space check. A 77,824 x 53,248 8-bit grayscale mosaic needs approximately 4.14 GB of disk, RGB approximately 12.43 GB. The GUI operation is synchronous and may take significant time. Very large BigTIFF viewing depends on the TIFF reader; use the optional libvips reader for efficient display if Pillow cannot handle the file. Output is currently 8-bit, so quantitative 16-bit SEM data should not be processed with this mode until native-depth support is implemented.

## v1.8 overlap-aware SEM tile stitching

Use **Stitch selected SEM images** or **Stitch SEM image folder**, then choose
**Tile grid (automatic overlap alignment)**. This is preselected for
`Tile_ROW-COL...` filenames. Import uncut neighboring images from the same
physical layer, then give the assembled layer a name.

The filename provides topology, not the final pixel distance. Normalized
cross-correlation finds each horizontal and vertical neighbor's displacement,
refines it at original resolution, and fits a consistent global position graph.
The supported search range is **5-50% overlap**, with transverse drift up to
approximately **8%**. Images must have equal dimensions and at least 32 pixels
per side. Acquisition orientation is increasing rows downward and columns rightward.
Rotation, scale differences, reversed scan directions, and different delayering
levels require another registration workflow.

Flat areas, ambiguous repeating patterns, unrelated images, disconnected grids,
and inconsistent loops are rejected with an explanation. No guessed placement
is used after an alignment failure. Missing cells are allowed only if the
remaining neighboring tiles form a connected graph.

One uncompressed, disk-backed BigTIFF is written for the new layer. Source
images need no manual cropping. Original pixels are translated to integer
coordinates without geometric warping or averaging; overlaps use the later
tile in sorted row/column order. This can retain a brightness seam if exposures
differ. The sources remain unchanged. The output remains 8-bit, as in the
existing grid writer.

The `.sources.json` records each source's actual mosaic position, neighbor
displacements, correlation scores, missing cells, and the overlap policy.
These are image-registration results and do not verify electrical continuity.
The edge-to-edge mode remains available explicitly for already-cropped tiles.
Large output limits and disk-space checks from v1.6 still apply. Import remains
synchronous and may temporarily block the GUI.

Validation includes synthetic horizontal/vertical overlaps, transverse drift,
brightness offsets, coarse-to-full-resolution refinement, a consistent 2�2
grid, periodic ambiguity, textureless tiles, disconnected and inconsistent
graphs, and BigTIFF pixel/source-preservation checks. Original-acquisition validation is described in the v1.10 section below.

## v1.8.1 overlap ambiguity correction

Overlap matching now compares distinct local correlation maxima, rather than
treating the flank of one broad maximum as a second match. Plausible candidates
are refined and ranked using the entire shared image area. This also helps when
a narrow edge strip repeats but the rest of the overlap distinguishes positions.
Genuinely indistinguishable positions remain rejected. Error messages include
the best and runner-up full-overlap scores; successful registration records the
candidate count and runner-up score. The window title now displays 1.8.1.

## v1.9 scan acquisition geometry

Automatic Tile Grid mode now correlates the **complete shared area for every
coarse candidate translation**, using intensity and local detail to reduce
the influence of illumination gradients. It no longer rejects an image merely
because more than 16 correlation maxima were found. Up to 32 leading maxima
are refined at original pixel coordinates using samples distributed across
the overlap; the sources are not resampled for output.

Horizontal and vertical neighbor candidates are grouped separately. A unique
shared scan-step model can resolve individually ambiguous pairs. Multiple
equally plausible scan-step models still require acquisition information.
The final position graph must remain connected and consistent.

Standard TIFF **XPosition (286), YPosition (287), XResolution (282),
YResolution (283), and ResolutionUnit (296)** can constrain the displacement
when both images use compatible physical units and resolution. Zero/absent
position deltas are not interpreted as measured overlap. Vendor-specific
stage metadata is not guessed or automatically converted.

If you know the overlap configured in the SEM scan software, select
**Tile grid (known acquisition overlap)**. Enter the horizontal and vertical
percentages from that acquisition. These constrain the expected origins,
including a near-zero transverse step, and are checked against image contents.
The dialog defaults are examples, not detected values. Filenames contain row
and column indices but do not themselves specify pixel pitch or overlap.
Exact zero-overlap acquisitions should use the existing edge-to-edge mode.

The source sidecar records requested overlap, positional hint source, candidate
counts, scores, and selection by shared grid step. Purely periodic images with
no unique features, no usable positions, and no known scan pitch can have
several mathematically equivalent alignments. The program reports that
ambiguity instead of inventing a scan step.

Synthetic regressions cover whole-area FFT normalization, known acquisition
steps and calibrated TIFF positions on periodic textures, shared grid
disambiguation, genuinely ambiguous shared steps, and more than 16 maxima.
Original-acquisition validation and FEI metadata support are described below.

### v1.9.1 large-tile coarse-search correction

The coarse-search threshold accounts for sampling-phase differences introduced
when large tiles are reduced for FFT matching. Every accepted displacement must
still pass the original-resolution feature-correlation threshold. A regression
uses 4096-pixel-wide sources shifted by 3001 pixels horizontally and 3 pixels
vertically, recovering the exact original-resolution displacement.

## v1.10 FEI/Apreo acquisition support and SEM noise handling

For unrotated FEI/Thermo Fisher SEM TIFFs with calibrated acquisition XML in
tag **34683**, automatic Tile Grid mode now reads stage X/Y, pixel size in
metres, scan rotation and beam shift. Image Y runs opposite to stage Y for this
supported acquisition orientation. The parser validates common pixel scale,
stage rotation, constant beam shift and plausible neighbor spacing. Unsupported
metadata does not silently receive a guessed calibration.

This provides the measured mosaic geometry before image matching. Gaussian
noise suppression followed by a wider bandpass prevents high-frequency SEM
shot noise from dominating the detail correlation. Image alignment searches
within a bounded neighborhood of the measured stage displacement. Reliable
image matches refine the tile origins using a robust global fit with soft
stage-position priors. Stage positioning can differ from actual image alignment
by several dozen pixels, so metadata does not impose an exact two-pixel search.

Textureless or genuinely ambiguous image neighbors keep their measured FEI
layout and are explicitly marked **metadata_only** for review. Inconsistent
image constraints are downweighted; fitted seam residuals over eight pixels
are marked for review. A maximum field-relative drift limit prevents runaway
image fits. The sources sidecar records expected stage displacement, measured
image alternatives, selection method, fitted displacement, residual and review
state. This is image assembly; it does not establish electrical continuity.

Use **Tile grid (automatic overlap alignment)** with images from one physical
layer. No overlap percentage or manual cropping is required for a supported
FEI acquisition. The import shows alignment and writing progress and can be
cancelled; partial TIFF output is removed before a layer is added. The completion
status reports the number of neighbor connections marked for review.

Validation on the supplied local acquisition identifies an approximately
**10% nominal overlap** (3686.4-pixel median step for 4096-pixel tiles), with
slightly different boundary steps. The original v1.9.1 rejection was reproduced
on the first M1 pair. Real 2�2 samples from M1, M2, M3 and Poly assemble using
the corrected metadata and image matching. Synthetic regressions cover
independent SEM-like noise, stage-position error, unit/rotation validation,
metadata-only layout, bounded drift, BigTIFF provenance and cancellation cleanup.

The Windows workflow now builds pushes to main and the development branch.
Automatic release publication runs from main; development pushes build artifacts
without publishing a release.
Full local M1 validation assembled all **247 source tiles** and **462 neighbor
connections** into a **69,982 × 47,912** BigTIFF (3,353,043,120 bytes).
443 neighbor connections were image-refined; 19 required measured-geometry
fallback. The final fit marked 21 connections for review, including two
image-refined connections with larger loop residuals. Nine source-center pixel
samples matched the written mosaic, and the full-chip overview was inspected.
These review flags remain material when tracing conductors across tile seams.

## v1.10.1 BigTIFF overview display correction

The virtual TIFF pyramid now samples **both X and Y** by the selected level
factor. Previously only Y was subsampled while the display buffer advertised
a reduced X dimension; Qt interpreted these overlong rows with the wrong
stride, producing horizontal streaks and a distorted overview.

The renderer checks tile shape and byte count before creating a Qt image.
Fractional minification uses smooth display interpolation; magnified pixel
views keep nearest-pixel rendering. Regression coverage compares complete
tiles with direct two-axis source samples at every pyramid level, including
odd dimensions, edge tiles, RGB/RGBA and 16-bit inputs. The corrected reader
and actual Qt scene rendering were checked against the complete local M1 TIFF.

This changes display only. Existing source TIFFs, stitched mosaics, project
coordinates and feature coordinates need no reconstruction or conversion.
Restart with v1.10.1 and reopen the existing project.

## v1.10.2 bounded previews for automatic overlay alignment

Auto-align no longer opens a complete multi-gigapixel TIFF through Pillow.
Uncompressed TIFF mosaics use the memory-mapped reader and streamed box averaging
into a preview of at most 1536 pixels per side. Temporary reductions use source
row bands; no full-resolution grayscale image is allocated. Up to four small
read-only previews are cached and invalidated by file size/mtime. Pillow's
decompression protection remains enabled.

The two mosaics use **one common source-pixel sampling step**. Different mosaic
widths and heights are padded on a common preview canvas instead of independently
stretched or rejected. Images must still share pixel scale and orientation.
The result remains a translation in original base-image coordinates.

A low phase-correlation response is rejected without changing the stored
alignment. The message now explains that different layer structure, rotation
or scale changes can prevent translation-only matching. This is not a general
affine or nonrigid inter-layer registration method.

Validation covers a 225-megapixel TIFF with Pillow decoding explicitly forbidden,
partial box-average blocks, 16-bit previews, displacement direction, unequal
mosaic dimensions and flat-image rejection. All 71 local regression tests pass.
The existing large M1/M2/M3/POLY project TIFFs were read successfully: M1/POLY
produced a provisional translation candidate, while M2 and M3 had insufficient
phase correlation. Those weak matches must not be applied as verified alignment.
No source TIFF, annotation or existing project alignment was modified by validation.

Restart with v1.10.2 and reopen the existing project; restitching is unnecessary.



## Grouped menus and global annotation clear (v1.10.3)

Commands are grouped under Project, Layers, Annotations, Traces, Vias, Devices,
Analysis, Export and View. The compact quick-access toolbar keeps Open project,
Mark point, Overlay layer and Fit visible.

**Annotations → Clear all annotations...** clears the whole project's markers,
trace/via/MOS candidates (all review states), manual connections, MOS devices
and logic cells/pin mappings across every layer. Confirmation defaults to Cancel.
Layers, source and stitched images, and alignment offsets are retained.
Before deletion a complete SQLite backup is saved in the project's
`annotation_backups` folder. If backup or deletion fails, annotations are retained.
To restore, close SiliconRE, keep a copy of the current database, and replace
`project.sqlite3` with the chosen backup database. Existing exported files are untouched.


## Manual layer correction and MCP image screening (v1.11.1)

Choose a base layer, then **Layers → Overlay layer**, then
**Layers → Manual overlay correction...**. The dialog previews X/Y offset,
clockwise rotation and uniform scale live. Use the spin-box arrows for small
steps (0.01 degree / 0.01 percent), or type a larger value. Save stores the pair;
Cancel restores the previous view. Reset sets (dx,dy,rotation,scale) to (0,0,0,1)
in the preview and still requires Save to persist.

Coordinates use the original image pixels: X right, Y down, origin at the
top-left. Rotation and scaling are around the overlay's (0,0), followed by
translation in base pixels. Adjust angle/scale first and then offsets.
This is a rough registration aid, not a validated automatic registration.
Original image files, annotations and their source-layer coordinates are retained.
Legacy translation-only alignments automatically gain zero rotation and scale 1
when saved/opened by the GUI. Reverse layer pairs use the inverse transform.
Saving one direction removes a stale saved reverse entry.

Translation-only autoalignment will not overwrite an active manual rotation or
scale. Via pairing uses the full saved transform; the POLY/ACTIVE mask detector
requires pixel-aligned masks and does not silently ignore overlay transforms.

The standalone MCP executable still uses local **stdio**, without a network port.
Set **SILICONRE_PROJECT** to the folder containing **project.sqlite3** and launch
the executable from a compatible local MCP client. Replace the complete extracted
MCP distribution when updating; the new server includes image dependencies.

New MCP tools:

| Tool | Purpose |
| --- | --- |
| get_layer_info | Original width/height, coordinate convention and available alignment pairs |
| get_layer_alignment | Saved overlay-to-base matrix, angle, scale and translation |
| get_layer_overview | Anti-aliased grayscale overview with original-coordinate metadata |
| get_layer_region | Detailed region using original source-layer pixel coordinates |
| compare_layer_region | Base, transformed overlay and blend on exactly the same base-coordinate grid |
| plan_layer_scan | Paginated overlapping screening rectangles; no automatic inspection claim |

For example, request an M1 overview, then compare M1 with poly at
x=10000, y=12000, width=4096, height=4096. The comparison requires a saved alignment
and reads your GUI correction. Each request returns PNG image content and JSON
metadata, including source dimensions, requested rectangle, output scale,
transform and coverage. Transparent regions have no image data. Comparisons
do not automatically mark, accept or connect features.

Use plan_layer_scan with layer=M1, tile_width=4096, tile_height=4096,
overlap_px=256, limit=25, then request the returned rectangles and continue from
next_index. This provides reproducible coordinates for a systematic review.

Outputs default to at most 1024 pixels/side (hard maximum 1536). At native detail,
one output pixel represents one original pixel; larger regions are reduced.
For fine contacts, request smaller regions rather than trusting an overview.
Large uncompressed TIFFs are memory-mapped and box-averaged in row bands; they
are not fully decoded into RAM. Other formats retain the 24-million-pixel decode
guard. These are grayscale inspection views, not scientific intensity exports.

The six image/geometry tools open the database read-only, do not migrate its
schema, and do not modify original images or annotations. The existing metadata
tools keep their existing schema behavior. Returned crops are sent to the MCP
client for review; a local connection does not imply local-only AI processing.
No raw SEM sample images are included in this repository.

Installing/connecting the MCP client remains a separate step: adding these tools
does not automatically install a ChatGPT desktop plugin.


## Mouse tools and hand overlay adjustment (v1.11.2)

The quick-access toolbar includes three visible, mutually exclusive mouse tools:

- **Pointer / neutral** (arrow icon, **Esc**): exit point marking or overlay mode
  without deleting annotations. Select/move trace boxes as before, or drag the
  background to pan the view.
- **Mark point** (crosshair icon/cursor): click to annotate. Click the tool again,
  select Pointer, or press Esc to leave this mode.
- **Move overlay** (hand icon): choose an overlay layer first, then drag it with
  the left mouse button. The cursor closes during dragging. The base image,
  existing annotations and viewport stay in place.

Overlay translation is measured in scene/base-image pixels at the current zoom.
Releasing the mouse saves the layer-pair transform, retaining its rotation and
scale, so MCP comparisons immediately use the new offset. A click without moving
does not save. Escape, choosing Pointer, changing layers, losing focus, or closing
the window cancels an unfinished drag. A database save failure restores the
previous overlay position. Wheel zoom also cancels an unfinished drag.
Use **Manual overlay correction...** for rotation, scale and numeric offsets.

## Regional registrations and MCP write access (v1.12.0)

The MCP server can now **write research records into the active project**:
regional overlay registrations, reference-point pairs, source-coordinate points,
trace polylines, contact hypotheses, regions, labels and review notes. The GUI
and MCP share these records in `project.sqlite3`. Original SEM images are never
rewritten. Use an existing project selected by `SILICONRE_PROJECT` as before.
Restart the updated MCP server and refresh the client's tool list/permissions.
Grant its new write tools in your MCP client if requested; the server itself
needs filesystem write permission to that project directory. There is no new
network listener or remote arbitrary-file write tool.

### MCP tools

| Tool | Effect |
| --- | --- |
| `list_analysis_records` | Read regional alignments/evidence, optionally filter by type, layer and status |
| `save_regional_alignment` | Create/update a regional overlay-to-base transform and reference pairs |
| `save_analysis_evidence` | Create/update point, trace, contact, region or note records |
| `delete_analysis_record` | Reversibly delete one unreferenced research record |
| `list_analysis_history` | Read persistent history, including actor, time and undo/redo state |
| `undo_analysis_change` / `redo_analysis_change` | Reverse/reapply a research change, guarded by history sequence |

A saved regional transform has its own ID and base-coordinate rectangle
`[x,y,width,height]`. It **does not replace the global layer-pair alignment**.
Pass its ID as `alignment_id` to `compare_layer_region`. The image comparison
rejects rectangles outside that ROI, rejected alignments and different layer
pairs. Regional transforms are selected explicitly; overlapping regions never
silently choose one another. Reverse-pair regional use requires a separately
specified region; it is not guessed. Without `alignment_id`, comparison retains
its existing global-alignment behavior.

Example `save_regional_alignment` arguments (adapt coordinates to your images):

```json
{
  "base_layer": "M1",
  "overlay_layer": "poly",
  "roi": [1000, 1000, 800, 600],
  "name": "Flash edge - contact check",
  "fit_mode": "similarity",
  "reference_points": [
    {"source": [1010, 1015], "target": [1000, 1000]},
    {"source": [1710, 1015], "target": [1700, 1000]},
    {"source": [1310, 1415], "target": [1300, 1400], "check": true}
  ],
  "note": "Two fitting landmarks; a third point held out for inspection"
}
```

Reference `source` coordinates belong to the overlay; `target` belongs to the
base. Similarity fitting needs two distinct training pairs; affine fitting needs
three non-collinear training pairs. `check:true` points are **not fitted**.
Residuals are reported per pair in base pixels, with the check/training flag.
They are measurements, not confidence scores or proof of via identity. To store
a manual transform, supply a finite orientation-preserving affine `matrix`
(3x3, overlay to base) instead. It must have singular scales in 0.01..100.
A `confirmed` regional registration requires an independent check pair and a
review note; the user still decides whether its measured errors are acceptable.

Example `save_analysis_evidence` arguments:

```json
{
  "kind": "contact",
  "label": "N2 possible M3/M2 transition",
  "geometry": [
    {"layer": "M3", "points": [[975, 537]]},
    {"layer": "M2", "points": [[876, 659]]}
  ],
  "status": "candidate",
  "note": "Illustrative coordinates only; inspect your actual source layers"
}
```

Contact records require exactly one original-image point on each of two distinct
layers. A trace has at least two vertices in its source layer. Each point remains
in its original source frame; saving or applying an alignment never moves it.
Optional `references` contains existing research record IDs, for example the
regional registration used during review. Evidence also retains a snapshot of
the referenced record and revision, so later alignment edits cannot rewrite the
registration context of an earlier observation. All writes validate layer names and
image bounds. Default status is `candidate`; `confirmed` and `rejected` require
a review note. **Confirmed is an explicit review claim; research evidence never
adds an electrical graph edge or identifies a TPI/Flash-controller function.**
Use the existing electrical connection workflow separately when justified.

### Desktop workflow

Open **Analysis → Research evidence**. The dock lists both GUI- and MCP-created
records for the current layer. Press **Refresh** after MCP edits; records are
not polled automatically. Orange dashed records are candidates, green records
are confirmed and red dashed records are rejected; tooltips show IDs and notes.

- **Point** starts from the current viewport center; edit its source coordinates
  and label in the dialog.
- **Draw trace** lets you click source-image vertices. Enter opens the save/review
  dialog, Escape cancels. Pointer mode remains available throughout.
- **Contact / region…** creates a two-layer contact, a visible-area polygon or a
  coordinate-anchored note. Contacts now open two source views: click the base
  point first and the corresponding overlay/source point second. Each remains
  in its original layer coordinates; no correspondence is invented.
- **Save regional overlay…** stores the current overlay matrix and visible ROI,
  which can be edited with reference pairs in the structured JSON dialog.
  Set `matrix` to `null` to fit the pairs, and use `fit_mode` similarity/affine.
- Select the saved region and press **Apply region**. The overlay is clipped to
  its ROI. Global manual/automatic alignment is blocked while that regional
  overlay is active. The hand tool updates only the selected regional record,
  preserves its affine terms and resets review status to candidate.
- **Global overlay** returns to the existing global pair transform. **Edit /
  review…** edits coordinates, reference pairs, status and notes. **Export JSON**
  exports all current research records plus up to 200 history summaries.

### Persistence, undo and compatibility

Every research create/update/delete is an atomic SQLite savepoint with before
and after payloads in persistent project history. Updates/deletions require the
record's current `expected_revision`; undo/restoration uses monotonic revisions,
so an old MCP edit cannot overwrite a subsequently restored version. MCP undo
and redo require the relevant `expected_seq` from `list_analysis_history`.
The history is project-wide across GUI and MCP sessions; a new write after undo
abandons the old redo branch. Layer switches/restarts retain records and history.

Undo/redo applies to these new research operations, not older trace/via/global
alignment editing. **Clear all annotations** also clears research evidence,
retains global/regional registrations and creates the existing database backup.
Clear-all disables old research undo/redo branches; restore that operation from
its full backup rather than resurrecting dangling evidence references.

Old projects need no conversion before read-only image/research queries. The
new research tables are created on the first research write. Read-only queries
still do not create/migrate tables. No raw project images or case data are
included in this repository. Existing GUI drawing, electrical net reconstruction
and global alignment APIs retain their original coordinate conventions.

### Native-pixel tracing instead of rectangle-only detection

The default **Traces → Detect trace paths** command now extracts actual ordered
centerline vertices in the visible source-image ROI, rather than treating a
bounding rectangle as a wire. **Research evidence → Extract centerlines** does
the same. Existing rectangle candidates remain available as the explicitly named
legacy tool and are preserved in old projects.

MCP has two corresponding tools:

- `preview_trace_paths`: read-only native-pixel segmentation and centerline graph.
- `extract_trace_paths`: write the extracted polylines into the shared research
  records, always as candidates. The entire extraction save is atomic.

Both take `layer`, integer `x`, `y`, `width`, `height`, `threshold` (0=Otsu),
`min_area` and `invert`. The ROI is limited to 2 million native pixels. Threshold
segmentation removes only small components; it does not close gaps or join nearby
lines. Zhang-Suen thinning preserves a pixel skeleton. Each graph edge is visited
once; maximal paths split at junctions, and closed loops remain closed. Native
pixel centers are stored as source coordinates; there is no contour-to-box or
centroid-to-centroid shortcut. Dense or unconverged extraction is rejected with
a request to reduce the ROI, rather than returning truncated traces.

Saved provenance includes the ROI, threshold, method, length, component, branch/
endpoint type and whether the component touches the ROI border. Such border
contact means a displayed end must not be treated as a physical wire endpoint.
The GUI draws the polylines and their ends, including junction indications.
Threshold bridges and apparent crossings remain unverified image topology;
centerline extraction does not prove an electrical net, connection to another
layer or TPI/Flash-controller function. Review smaller native-detail crops and
record contacts separately when supported by evidence.

### Click reference pairs and inspect contacts (v1.12.1)

**Research evidence → Pick reference pairs…** opens independent base and overlay
source views. A short click picks a point; dragging pans and the wheel zooms.
Click the **base/target first**, then the corresponding **overlay/source** point.
Each view reports its original-coordinate crop and sampling scale. Use **Choose
source crop…** to navigate or reduce a large crop for native detail. Initial crop
positions are navigation defaults, not inferred matches.

Pairs appear numbered in both views and in a table. Add at least two distinct
training pairs for a similarity transform or three non-collinear pairs for an
affine transform. Mark additional pairs with **New pair is an independent check**,
or change their table checkbox. Check points are excluded from fitting. **Calculate /
check** reports per-point errors plus separate training/check summaries in base
pixels. Removing a pair and repicking replaces a mistaken match. **Use base crop
as validity ROI** explicitly selects where the fitted transform may be applied.

Save records the name, original-coordinate pairs, check roles, model, ROI,
residuals, status and review note in the existing reversible research history.
Confirmed registration still requires a check pair and note. No residual is
converted into a contact probability. **Edit / review…** reopens point-based
registrations; **Advanced record JSON…** retains the numeric editing workflow.
**Save regional overlay…** remains available for a manually adjusted matrix.

**Contact / region… → contact** now uses the same two-view point picker instead
of requiring you to type the peer coordinates. One explicitly clicked point is
stored on each layer. Select a saved contact and press **Review contact…** (or
**Edit / review…**) to load its two source detail images side by side.

The review dialog lets you explicitly select a regional registration for those
two layers. It shows training/check residual summaries and the geometric
displacement between the two chosen contact points. An optional second regional
registration can map a third layer into either contact layer's frame. That third
view is labeled **predicted context only**, not a third observed contact. Wrong
layer pairs, rejected alignments, out-of-ROI mappings and out-of-image context
points are rejected. No region or reverse transform is silently chosen.

Select 32–1024 crop pixels, then **Load / reload details**. Source views retain
original coordinates and can be zoomed or panned independently; the observed
points and predicted context are marked differently. Selecting different
settings invalidates the loaded review until you reload. Save your candidate /
confirmed / rejected decision and reason. This adds no electrical graph edge.
The record retains the viewed crop rectangles, source-image PNG hashes, sampling
scales, contact revision and registration IDs/revisions. Saving refuses a changed
contact, changed registration or changed crop pixels; reload and inspect again.
These hashes describe the exact returned source crops, not the entire SEM file.

MCP exposes the same workflow:

| Tool | Effect |
| --- | --- |
| `preview_reference_fit` | Unsaved similarity/affine fit and separate holdout residuals |
| `get_contact_review` | JSON review metadata plus two or three source PNG detail images; read-only |
| `review_contact` | Guarded, undoable decision using the exact loaded views |

Call `get_contact_review` with `contact_id`, optional `alignment_id`, optional
`context_alignment_id`, and `crop_size` (default 256). For `review_contact`, pass
those same arguments, `expected_revision` from `contact_revision`, your `status`
and `note`, plus `expected_image_hashes` mapping each returned view's `layer` to
`image_sha256`, and `expected_registration_revisions` mapping each returned
registration record's `id` to its `revision` (empty object when none is selected).
A successful write is visible in the desktop dock after Refresh and can be undone
through the existing GUI/MCP research history.

