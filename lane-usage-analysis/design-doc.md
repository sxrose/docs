# Design Doc: Lane Usage Analysis for Vector Values

## 1. Summary

A function-level MLIR analysis that records vector values produced by registered producer ops and values derived from them, computing a `BitVector` of lane usage for each: bit 0 means the lane's meaningful produced value is certainly not used, bit 1 means it may be used. Ordinary lanes carry meaningful SSA values; a registered producer may instead mark lanes such as masked-off padding as inactive, in which case padding-only observation does not count as meaningful-value use. The analysis itself knows no producer op; the client decides which ops produce tracked roots.

The analysis is flow-insensitive and sound by construction. Unknown users demand all lanes, while explicitly modeled control-flow forwarding and lane-wise derivation preserve precision. Values forwarded across control-flow edges share usage through alias classes. Values produced by modeled derivation ops carry provenance, so demand on a derived result propagates back to the producer lanes that may contribute to it.

Consumers and derivation ops are described through op interfaces, so the analysis does not assume that vector-dialect ops are the only consumers or producers of derived values. This matters because it will run on IR containing a custom dialect.

## 2. Goals and Non-Goals

**Goals**

- One ordered walk over the function body, with no global fixpoint iteration over the IR.
- Sound over-approximation: a 0 bit is a guarantee, a 1 bit only means "may".
- Correct on IR with arbitrary custom-dialect ops; unknown ops cost precision, but not correctness.
- Decoupled from any particular producer op: the user registers producers.
- Identity forwarding across describable control-flow edges without eagerly demanding all lanes.
- Transitive, lane-wise demand through explicitly modeled derivation ops.
- Cheap query API usable from passes.

**Non-goals**

- Interprocedural reasoning (values crossing `func.call` or returned are fully used).
- Scalable vectors; only vectors with statically known shape are tracked.
- Path-sensitive or program-point-specific usage; each value or alias class has one flow-insensitive mask.
- Automatic derivation semantics for arbitrary ops; an op without a dependency model remains a conservative consumer.
- Unifying control-flow edges whose value types differ or whose semantics the control-flow interfaces cannot describe.
- Rewriting IR; this is an analysis only.

## 3. Definitions

- **Producer**: an op kind registered with the analysis (5.1), together with a callback that decides which of its results are tracked roots.
- **Tracked root**: an SSA result of a registered producer for which the callback succeeded and whose type is a `VectorType` with a statically known shape.
- **Derived value**: a fixed-width vector result with an explicit lane-dependency path to at least one tracked root.
- **Tracked value**: a tracked root, a derived value, or a value in the same control-flow alias class as one of these. Results of unregistered ops with no such path are untracked.
- **Alias class**: a union-find class of fixed-width vector values connected by identity forwarding across control-flow edges. All members share one demand mask.
- **Lane**: one element of the vector, identified by the row-major linearization of its position. For `vector<AxBxCxT>`, lane = `(a*B + b)*C + c`. A rank-0 vector has one lane.
- **Lane usage mask**: `BitVector` of size `numElements`, initialized to all 0. Bits are only ever set, never cleared.
- **Inactive lane**: a lane a tracked root reports as holding no meaningful value. Inactive lanes are pinned to 0 in that root's exposed usage mask whatever the consumers do, so a 0 there means the lane's produced value is not used.
- **Demand**: a user demands lane `i` of an operand if executing the user may observe a meaningful value carried by that lane. Ordinary lanes carry their SSA value as meaningful content. For a tracked root, producer-reported inactive lanes carry no meaningful produced value, so observing only their padding is deliberately excluded from the exposed root query. Demand on a derived value also reaches every source lane on which the demanded result lane may depend; root-specific filtering is applied only when exposing that root's result.
- **Lane-dependency map**: for a derived result lane, the set of lanes in each vector operand that may contribute to it. Maps point backward, from result lanes to operand lanes.

For a dependency from result `r` to operand `v`, let `deps[j]` be the set of operand lanes on which result lane `j` depends. Demand `D` on `r` produces demand on `v` equal to the union of `deps[j]` for every set bit `j` in `D`. A map may be one-to-one, many-to-one, or one-to-many and may name multiple operands.

The lattice per alias class is (`BitVector`, ⊆), bottom = all zeros, top = all ones, join = bitwise OR. Dependency propagation is monotone: adding demand or dependencies can only set more bits.

Internal class demand is recorded before producer-specific inactive-lane filtering. This allows classes containing multiple roots with different inactive lanes to share demand safely. Each tracked root applies its own inactive mask when answering queries.

## 4. Algorithm

The analysis makes one def-before-use walk over the function. Ordinary SSA definitions therefore install provenance before derived results are used. Control-flow aliases require no such ordering: their shared masks and late dependency propagation handle back edges and values whose tracked status becomes known only later.

Conceptual state and operations:

```
analyze(func, producers):
  classes       : union-find over fixed-width vector values
  demand[c]     : shared BitVector for alias class c
  dependencies[c]: lane-dependency records with destination c
  roots         : per-producer-result {class, inactive}

  addDemand(value, lanes):
    c = find(value)
    new = lanes & ~demand[c]
    if new.empty(): return
    demand[c] |= new
    for dependency in dependencies[c]:
      addDemand(dependency.source,
                dependency.mapBackward(new))

  mergeForwardingEdge(sourceValue, targetValue):
    if complete types, shapes, or lane counts differ:
      // Complete type equality includes element type and any type encoding.
      // Equal shapes and lane counts alone do not prove identity forwarding.
      addDemand(sourceValue, allLanes(sourceValue))
      return
    union(sourceValue, targetValue)
    // The representative owns the OR of both demand masks and all dependency
    // records from both classes. Propagate accumulated demand through any
    // newly reachable dependencies.

  func.walkInDefBeforeUseOrder(op):
    create class entries for relevant fixed-width vector values
    register all producer results, including results with no users

    enumerate independently:
      - identity-forwarding control-flow edges;
      - one dependency model attempt per vector result;
      - direct terminal observations of operands;
      - otherwise unknown uses.

    for identity-forwarding edge:
      mergeForwardingEdge(operand, receiving block argument or result)

    for each vector result:
      if its dependency model succeeds:
        add dependency records for every explicitly covered result/operand
        contribution, including covered empty dependencies
        propagate any demand the result class already has
        for every result/operand contribution left uncovered:
          addDemand(operand, allLanes(operand))
      else:
        // Without a model for this result, another result's successful model
        // cannot prove which operands this result observes.
        for every vector operand with unknown contribution to this result:
          addDemand(operand, allLanes(operand))

    for direct terminal observation, independently of result models:
      if LaneUsageOpInterface reports lanes:
        addDemand(operand, reportedLanes)
      else:
        addDemand(operand, allLanes(operand))

    for otherwise unknown use:
      addDemand(operand, allLanes(operand))
```

The implementation must process forwarding edges, dependency installation, and accumulated demand coherently when classes merge. In particular:

- A use may be visited before its value is connected to a tracked root. The alias class still records the demand; a later merge exposes that demand to every root in the class.
- A class may gain a new dependency after it already has demand. Installing or merging dependencies propagates the existing mask through the new records.
- A dependency may point back into its own alias class through a loop. `addDemand` stops when no new bits are set, so cycles terminate.
- A derived result with multiple tracked operands has one dependency record per operand. Demand propagates through all of them.
- Edges whose operand and target types differ, or that the control-flow interfaces cannot enumerate, use the all-lanes fallback on the source operand.

Each semantic **contribution** is handled exactly once; classification is not a mutually exclusive final label for an `OpOperand`. Successful maps for all of an op's vector results compose, and direct terminal observations compose with those maps. A successful model for one result never covers the same operand's contribution to another result. If any result model fails or leaves a contribution uncovered, that unknown contribution receives conservative demand even when another result precisely models the same operand. A successfully forwarded branch operand is not also treated as a generic terminator use unless the op has a separately reported direct observation. OR-joining makes duplicate physical visits harmless, but the implementation must not use one result's coverage to suppress another result's fallback.

Properties:

- **Flow-insensitive**: masks union uses over all paths, including nested regions and loop bodies. There is no program-point state.
- **Single ordered IR walk**: the IR is not revisited by a global solver. Demand propagation may revisit alias classes or dependency records when new bits or edges appear, but every class lane changes only from 0 to 1 and propagation stops when no bits change.
- **Conservative defaults**: calls, returns, unknown terminators, undescribed control-flow edges, unknown ops, failed interfaces, and dynamic dependency maps demand all lanes of the relevant operands.
- **Producer-agnostic**: the walk consults only the producer registry to establish roots. With an empty registry nothing is exposed as tracked and every query answers conservatively, although an implementation may still build temporary forwarding state.
- **Precise nested uses**: uses of a tracked value inside nested regions remain ordinary uses. Explicit forwarding into or out of regions is unified only when the control-flow interfaces describe it.
- **Cost**: one ordered IR walk plus near-constant amortized union-find operations and monotone demand propagation. With `E` dependency records, at most `L` lanes per class, and `W` words per mask, a straightforward implementation has worst-case propagation cost `O(E * L * W)` when edges are rescanned for newly set lanes, in addition to consumer-query and mapping costs. Memory is `O(V + M + C * W)`, where `V` is vector-value bookkeeping, `M` is the stored dependency-map size, and `C` is the number of live alias classes. This supersedes the earlier one-mask-per-registered-result bound.

## 5. Extension API

### 5.1 Producer registration

The user decides which producers participate by registering them when the analysis is constructed. Registration is per op kind; the callback decides per result.

```
using LaneProducerFn =
    std::function<LogicalResult(OpResult result, BitVector &inactive)>;

class LaneUsageAnalysis {
public:
  struct Options {
    // Registers a producer by op name.
    Options &addProducer(OperationName name, LaneProducerFn fn);
    template <typename OpT>
    Options &addProducer(LaneProducerFn fn);
  };
  ...
};
```

Callback contract:

- `inactive` is passed pre-sized (one bit per lane) and all zero; the callback sets the lanes known to hold no meaningful value and returns success. Failure means the result is not a tracked root.
- Leaving `inactive` all zero is always legal.
- The analysis tracks only results of `VectorType` with a statically known shape, whatever the callback returns; callback success on any other type is treated as untracked.
- Registering the same op name twice is an error.

Producers are registered rather than declared through an op interface because which ops are worth tracking is a decision of the analysis client, not a property of the op, and no op or dialect needs to be modified or linked in to be tracked.

#### Example: `vector.transfer_read`

Not built into the analysis; a client that wants it registers it, for example through a helper shipped with the vector-specific code:

```
options.addProducer<vector::TransferReadOp>(
    [](OpResult r, BitVector &inactive) {
      auto read = cast<vector::TransferReadOp>(r.getOwner());
      // Statically known mask: lanes disabled by the mask hold the padding
      // value, not memory contents; report them as inactive.
      // Dynamic mask / in_bounds: carry no per-lane information, leave zero.
      markLanesDisabledByConstantMask(read, inactive);
      return success();
    });
```

A 0 bit on a lane disabled by a constant mask therefore means no memory-derived value of that lane is used, not that the padding value is unused.

### 5.2 Terminal consumer interface

```
def LaneUsageOpInterface : OpInterface<"LaneUsageOpInterface"> {
  let methods = [
    InterfaceMethod<
      "Sets the lanes of `operand` this op may read. Failure means unknown; the caller assumes all lanes.",
      "LogicalResult", "getUsedLanes",
      (ins "OpOperand &":$operand, "BitVector &":$used)>
  ];
}
```

This interface describes demand at a terminal use that is not represented as result-to-operand provenance. Dialects can implement it on their ops or attach it as an external model. Contract: implementations must never under-report; returning `failure()` is always legal.

### 5.3 Lane-dependency interface

```
def LaneDependencyOpInterface : OpInterface<"LaneDependencyOpInterface"> {
  let methods = [
    InterfaceMethod<
      "Describes the operand lanes on which each lane of `result` may depend. Failure means unknown.",
      "LogicalResult", "getLaneDependencies",
      (ins "OpResult":$result, "LaneDependencyMap &":$dependencies)>
  ];
}
```

`LaneDependencyMap` is a library data structure, not an MLIR attribute. For each covered vector operand, it stores one source-lane set per result lane, using the linearization in section 3. Coverage is explicit: a covered empty lane set means "this operand contributes no lanes to that result lane," whereas an uncovered result-lane/operand pair means unknown and receives conservative demand. Both source and destination must have statically known shapes.

Contract:

- The op must be side-effect-free with respect to the modeled value derivation. If it observes operand lanes independently of the result dependencies, the model must report that direct demand separately or fail. Direct demand is added even when every result dependency model succeeds.
- Dependencies must over-approximate every operand lane that may contribute to each result lane. Under-reporting is invalid.
- A successful model covers only the operands and result lanes it explicitly describes. Any unmodeled observation follows the conservative consumer path.
- Models are attempted independently for every vector result of a multi-result op. A successful model for one result neither covers nor suppresses fallback for another result. Successful maps for different results compose, and every failed or uncovered contribution adds conservative demand.
- Dynamic or unrepresentable mappings return `failure()`. Every vector operand whose contribution to that result is unknown then demands all lanes; by default this is every vector operand of the op. That result receives no provenance from the op, without discarding provenance successfully established for other results.
- Returning `failure()` is always legal. External models allow custom and upstream ops to opt in without modification.

### 5.4 Initial consumer and dependency models

- Elementwise `arith.*` and `math.*` ops with fixed-width vector results: result lane `i` depends on lane `i` of each vector operand with the same shape. Other operand/result shape combinations need an explicit map or use the conservative fallback.
- `vector.extract` with static positions and a fixed-width vector result: dependency map selecting the source sub-block. With a scalar result, terminal demand selects the source lane or sub-block as applicable. Any dynamic position demands all source lanes.
- `vector.extract_strided_slice`: dependency map for lanes inside the slice.
- `vector.shuffle`: dependency map following the static mask, including the correct source operand for each result lane.
- `vector.transpose`: dependency map using the permutation.
- `vector.shape_cast`: row-major dependency map when source and result lane counts match.
- `vector.broadcast` with a vector source: dependency map from each result lane to its source lane. A scalar source has no vector provenance to track.
- `vector.transfer_write`, `vector.store`, `vector.reduction`, calls, returns, and unmodeled operations: all lanes of every relevant tracked or potentially tracked vector operand.
- Unknown custom ops: all lanes, with no derived-result provenance. A custom op can recover precision through either interface or an external model.

These models describe value dependencies only; they do not assert that an operation is safe to erase.

### 5.5 Query API

```
class LaneUsageAnalysis {
public:
  LaneUsageAnalysis(Operation *funcOp, const Options &options);
  bool isTracked(Value v) const;
  const BitVector *getLaneUsage(Value v) const;    // nullptr if untracked
  bool mayBeUsed(Value v, unsigned lane) const;    // untracked -> true
  bool isCompletelyUnused(Value v) const;          // tracked and mask empty
};
```

Queries apply to tracked roots, derived values, and their aliases. Aliases return their shared class mask. A derived value's mask describes demand on that value; its source roots additionally include demand forwarded through the dependency map. A tracked root's exposed mask excludes its inactive lanes.

Untracked values always answer conservatively. For a tracked root, `mayBeUsed` and `isCompletelyUnused` concern meaningful produced values: both may report that an inactive lane/root is unused even when a consumer can observe its padding. Clients that need actual observation of padding must not use these filtered root queries for that purpose. Derived values and aliases retain their class-demand semantics.

Because the constructor needs the registry, the analysis is constructed directly by the client pass. A pass that wants `getAnalysis<>` defines a thin subclass whose `Operation *` constructor forwards its fixed default `Options` to the base constructor. Invalidation follows the default pass-manager rules.

## 6. AscendNPU-IR Integration and Portability

This section binds the generic design to AscendNPU-IR without changing the
algorithm in sections 3–5. The core analysis remains dialect- and
architecture-neutral.

### 6.1 Pass infrastructure and analysis construction

The analysis itself is not a pass and does not need a pipeline CLI. A client
that analyzes one function should be a function-anchored
`OperationPass<func::FuncOp>` (rather than a module pass that keeps one analysis
for all functions). 

There are two intended construction modes:

- **Direct construction:** `LaneUsageAnalysis(funcOp, options)` is appropriate
  for a one-off client, a custom producer registry, or a module pass analyzing
  several functions. Its lifetime is the client pass invocation or a narrower
  scope. It is not entered in the `AnalysisManager` cache.
- **Cached construction:** a thin `ConfiguredLaneUsageAnalysis` subclass supplies
  a fixed default `Options` registry from its `Operation *` constructor. A
  function pass obtains it with `getAnalysis<ConfiguredLaneUsageAnalysis>()`.
  `getCachedAnalysis` is optional lookup only; it must not silently construct an
  analysis with a different producer policy.

### 6.2 Framework, lattice, propagation, and transfer-function binding

| Generic design component | AscendNPU-IR / MLIR binding | Portability boundary |
| --- | --- | --- |
| Function analysis | An analysis anchored at `func::FuncOp`, directly constructed or obtained from `AnalysisManager` | MLIR-specific adapter |
| Ordered IR walk | An explicit walk of the function's blocks, operations, and nested regions. `walkInDefBeforeUseOrder` in section 4 is conceptual pseudocode, not an assumed MLIR API. Lazy class creation plus late dependency/merge propagation handles uses encountered before provenance. | Replace the walker in an IR adapter; keep graph propagation unchanged |
| Control-flow discovery | `BranchOpInterface` for explicit successor operands, `RegionBranchOpInterface` for region entry/exit and region results, and `RegionBranchTerminatorOpInterface` for terminators such as `scf.yield` that supply region successor operands | MLIR interface adapter |
| Vector shape and lane count | `VectorType::getShape()` and `getNumElements()`, with scalable/dynamic/non-vector rejection | Shape/lane-linearization adapter |
| Lattice | `llvm::BitVector` per union-find representative; bottom all-zero, join OR, no clearing | Reusable with any fixed-width bitset implementation |
| Local worklist | An explicit queue of alias classes or `(class, newly-set lanes)` work items. Installing a dependency or merging classes enqueues only newly demanded bits. This is local monotone propagation, not an MLIR global dataflow solver. | IR-independent |
| Ordinary transfer functions | `LaneUsageOpInterface`, `LaneDependencyOpInterface`, and external models registered for upstream or custom ops | Interface lookup is MLIR-specific; returned maps are generic |
| Root transfer policy | The client's `Options` producer registry, keyed in MLIR by `OperationName` | Producer choice is client-specific; registration lookup is MLIR-specific |
| Conservative fallback | Unknown/failed models add all lanes for the relevant `OpOperand`; calls, returns, and unmodeled memory observations remain conservative | Generic policy |
| Query storage | Side tables keyed by `Value` and union-find representatives, owned by the analysis object | Replace `Value` keys with stable IR value IDs in another adapter |

The design deliberately does **not** instantiate
`mlir::dataflow::SparseBackwardDataFlowAnalysis`. That framework would supply a
global solver and program-point lattices, whereas this design has one
flow-insensitive mask per alias class and a small dependency graph. MLIR's
branch interfaces describe edges; they do not replace the local propagation
algorithm. A future port can reuse the bitset lattice, union/find, dependency
maps, and changed-lane worklist without reusing the MLIR walker or interfaces.

### 6.3 Result ownership, visibility, and invalidation

Production results live only in the `LaneUsageAnalysis` side tables: root
records, union-find classes, masks, and dependency records. They are not
written as op attributes, type attributes, or dialect metadata. Attributes would
mutate the IR being analyzed, become stale after rewrites, and couple clients to
a serialization format. Tests assert query results directly through the C++
API, so the analysis has no diagnostic-IR-output exception.

For direct construction, the client owns the result and must not retain it past
IR mutation. For cached construction, default MLIR `AnalysisManager`
invalidation is the baseline:

- A pass that changes operations, values, types, use lists, blocks, or control
  flow must let the analysis be invalidated and request it again afterward.
  Marking it preserved is incorrect even if the anchor `func::FuncOp` itself
  survives, because the side tables contain raw `Value` and `Operation *` keys.
- A genuinely read-only client may mark the configured analysis preserved (or
  preserve all analyses) so a later read-only client can reuse it.
- The baseline has no incremental update API and no custom `isInvalidated`
  exception. Adding mutation-aware updates is a separate design problem, not a
  license to retain stale masks.
- A mutating client that needs both pre- and post-rewrite results uses two
  distinct analysis instances and does not compare through dangling `Value`
  pointers.

### 6.4 Source and dependency layout in AscendNPU-IR

The preferred placement follows the repository's existing public `Analysis`
headers, cross-dialect `Interfaces`, and `BiShengIRAnalysis` implementation
target rather than putting the reusable core under one dialect:

- `bishengir/include/bishengir/Analysis/LaneUsageAnalysis.h` — public options
  and query API;
- `bishengir/lib/Dialect/Analysis/LaneUsageAnalysis.cpp`,
  `LaneUsageInterfaces.cpp`, and `LaneUsageModels.cpp` — generic algorithm,
  generated-interface definitions, and initial standard-dialect external
  models, added to `BiShengIRAnalysis`. This is the existing generic-analysis
  implementation location; `bishengir/lib/Analysis/` is intentionally not used
  because its current `TritonAscendAnalysis` target carries Triton-specific
  dependencies;
- `bishengir/include/bishengir/Interfaces/LaneUsageInterfaces.td`, its wrapper
  header, and `bishengir/lib/Dialect/Analysis/LaneUsageInterfaces.cpp` — the two
  op interfaces, following the repository's `add_mlir_interface` convention;
- dialect-owned or client-owned registration files for any future HIVM or
  HIVMAVE models — the only Ascend-dialect-dependent layer;
- `bishengir/unittests/Analysis/LaneUsageAnalysisTest.cpp` and its dedicated
  `BiShengIRLaneUsageAnalysisTests` target — focused C++ GTest coverage. No
  lit test-pass registration is required.

The core target should depend on MLIR IR, analysis support, and the lane
interfaces, not on HACC, HIVM, HFusion, HIVMAVE, or Triton. Standard-vector
model code may be a separate library so a client that supplies only custom
models need not link every model. Ascend-specific registration must be opt-in
by the client. External models follow the existing dialect-registry extension
and `Op::attachInterface<Model>` pattern; they do not require modifying
upstream op definitions. No change to `third-party/llvm-project` is needed for
this integration.

### 6.5 Pipeline and portability boundaries

The baseline adds no implicit invocation to either the membase (A3) or regbase
(A5) compile pipeline. A client selects the stage and target, runs after the
rewrites whose SSA form it wants to inspect, and consumes the masks before any
unpreserved mutation. The same core must work for A3 and A5 IR; architecture
selection belongs in producer/model registration or in the client pass.

Three layers should remain distinguishable if a non-MLIR port is ever required:

1. **IR-independent lane graph:** bitsets, union/find, backward dependency
   propagation, changed-lane worklist, and monotonicity rules.
2. **MLIR adapter:** `Value`/`Operation`, `VectorType`, function walking, branch
   interfaces, op interfaces/external models, and `AnalysisManager` lifetime.
3. **AscendNPU-IR adapter:** producer selection, any HIVM/HIVMAVE transfer
   models, kernel filtering, pipeline placement, and any future physical-lane
   mapping.

Only layer 3 is AscendNPU-IR-specific. Layer 2 is reusable across MLIR-based
IRs but must be hidden behind an IR adapter if source-level portability beyond
MLIR becomes a hard requirement. This preserves generality without claiming
that MLIR types themselves are IR-independent.

### 6.6 Open integration choices

The generic implementation does not select a first client or make a pipeline
change. One concrete future candidate is the existing cross-op active-lane
analysis request in
`bishengir/lib/Conversion/VectorToHIVMAVE/VectorToHIVMAVE.cpp`. Its producer
policy, logical-observation semantics, masked-store model, and rewrite predicate
are specified separately in `padding-select-consumer-design-doc.md`; they are not
implemented by the generic analysis. In particular, that proposal uses an
unfiltered `vector.transfer_read` producer rather than the optional
inactive-lane helper. The generic design also does not establish a need for
physical hardware-lane queries. If a client actually needs physical rather than
logical lanes, its mapping and precision requirements must be specified before
extending the API.

## 7. Design Decisions and Alternatives

**7.1 Flow-insensitive masks per alias class.** SSA gives one definition per value, while control-flow forwarding makes several SSA names denote the same value along different edges. A shared class mask unions all uses without introducing program-point state. OR-accumulation and union are commutative; late merges preserve demand recorded before the merge.

**7.2 Control flow: identity forwarding.** A tracked value passed through an edge described by `BranchOpInterface`, `RegionBranchOpInterface`, or `RegionBranchTerminatorOpInterface` is unified with the receiving block argument or result (`cf.br` operands, `scf.for` iter_args, and `scf.yield` successor operands). Complete source and target type equality is required, including element type and any type encoding/layout; equal shapes and lane counts alone are insufficient. Uses of any member then mark lanes for every tracked root in the class. Undescribed or type-changing edges still demand all lanes. This requires alias bookkeeping but avoids treating every branch, region-carrying op, or terminator as an all-lanes consumer.

**7.3 Lane-wise provenance forwarding.** For side-effect-free ops with explicit lane-dependency maps, users of a derived value mark only source lanes that may contribute to the demanded result lanes. This handles elementwise chains and lane-mixing ops without making every derivation an all-lanes consumer. Results without a dependency path to a registered root remain untracked, and unknown derivation ops remain conservative.

**7.4 Producers registered, semantics interface-driven.** The two sides differ in nature. Consumer demand and result-to-operand dependencies are semantic facts about ops, so they belong in interfaces or external models. The choice of which values establish tracked roots is client policy, so it lives in the registry passed to the analysis.

**7.5 One ordered walk with local monotone propagation.** Def-before-use traversal installs ordinary SSA provenance before use. Shared alias classes handle control-flow uses discovered before their forwarding edges. Installing dependencies and merging classes propagates already accumulated demand, and propagation stops on unchanged masks. This avoids a global IR fixpoint while allowing local dependency-graph revisits.

**7.6 Alternatives considered.**

- `mlir::dataflow::SparseBackwardDataFlowAnalysis`: provides a general solver for control flow and transitive demand, but requires solver infrastructure and global fixpoint iteration. The ordered-walk design keeps the implementation specialized to lane masks and explicit provenance.
- Existing AscendNPU-IR `AnalyzeArithVectorMask`: provides useful precedent for conservative lane-mapping restrictions and regression cases, but it is an HIVM transform that writes `annotation.mark` and mutates IR. It is not the reusable, read-only query-analysis host described here; compatible mapping tests may be reused without adopting its storage or rewrite architecture.
- Hard-coded switch over vector ops: rejected, breaks on custom-dialect ops.
- Per-op callback registries for consumers and dependencies instead of interfaces: rejected; interfaces keep the contracts next to the ops and work with external models.
- Producer op interface: rejected, ties the root-tracking decision to the op instead of the client (7.4).
- Treating all forwarded values and derivation ops as all-lanes consumers: rejected for the baseline because it loses precision on common loops and extract-after-elementwise chains. It remains the fallback whenever semantics are unknown.
- Prior art: LLVM InstCombine's demanded vector elements (`SimplifyDemandedVectorElts`).
