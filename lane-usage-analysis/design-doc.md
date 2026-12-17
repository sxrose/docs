# Design Doc: Lane Usage Analysis for Vector Values

## 1. Summary

A function-level MLIR analysis that records vector values produced by registered producer ops and values derived from them, computing a `BitVector` of lane usage for each: bit 0 means the lane's meaningful produced value is certainly not used, bit 1 means it may be used. Ordinary lanes carry meaningful SSA values; a registered producer may instead mark lanes such as masked-off padding as inactive, in which case padding-only observation does not count as meaningful-value use. The analysis itself knows no producer op; the client decides which ops produce tracked roots.

The analysis is flow-insensitive and sound by construction. Unknown users demand all lanes, while explicitly modeled control-flow forwarding and lane-wise derivation preserve precision. Values forwarded across control-flow edges share usage through alias classes. Values produced by modeled derivation ops carry provenance, so demand on a derived result propagates back to the producer lanes that may contribute to it.

Consumers and derivation ops are described through op interfaces, so the analysis does not assume that vector-dialect ops are the only consumers or producers of derived values. This matters because it will run on IR containing a custom dialect.

## 2. Goals and Non-Goals

**Goals**

- One ordered walk over the function body, with no global fixpoint iteration over the IR.
- Sound over-approximation: a 0 bit is a guarantee, a 1 bit means "may".
- Correct on IR with arbitrary custom-dialect ops; unknown ops only cost precision.
- Decoupled from any particular producer op: the user registers producers.
- Identity forwarding across describable control-flow edges without eagerly demanding all lanes.
- Transitive, lane-wise demand through explicitly modeled derivation ops.
- Cheap query API usable from passes.

**Non-goals**

- Interprocedural reasoning (values crossing `func.call` or returned are fully used).
- Scalable vectors; only vectors with statically known shape are tracked.
- Path-sensitive or program-point-specific usage; each value or alias class has one flow-insensitive mask.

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

The analysis makes one def-before-use walk over the function. Ordinary SSA definitions therefore install provenance before derived results are used. Control-flow aliases require no such ordering: their shared masks and late dependency propagation handle back edges and values whose tracked status becomes known only later. After the walk, a linear closure decides which classes are tracked.

Conceptual state and operations, in pseudo-C++ at the level of the shipped implementation:

```cpp
// ---- Analysis state (side tables only; the IR is never mutated) --------
UnionFind classOf;                    // one alias class per fixed-width vector value
struct Class {                        // stored per union-find representative
  BitVector demand;                   // OR-joined; bits only ever set, never cleared
  Vec<DepRecord> deps;                // backward map: per result lane, source lanes
  Vec<Value> roots;                   // tracked roots living in this class
};
struct DepRecord { Value source; PerLane<BitSet> lanes; PerLane<bool> covered; };
Map<Value, {BitVector inactive, BitVector exposed}> rootInfo;
WorkList work;                        // (classId, newlySetBits)

// ---- demand -------------------------------------------------------------
void addDemand(Value v, BitVector lanes) {
  Class &c = class(find(v));
  BitVector newBits = lanes & ~c.demand;      // monotone: only new bits proceed
  if (newBits.any()) { c.demand |= newBits; work.push({find(v), newBits}); }
}

// Propagate pending bits backward through dependency records until no new
// bit appears. Cycles terminate because bits are only ever set.
void drain() {
  while (!work.empty()) {
    (classId, newBits) = work.pop();
    // Resolve the CURRENT representative: a forwarding merge since the item
    // was pushed may have re-parented the class and moved its records.
    // Records are re-read by index, never held as references across the
    // addDemand below (a new source class can reallocate the table).
    for (DepRecord &dep : class(find(classId)).deps)
      addDemand(dep.source, mapBackward(dep, newBits));
  }
}
// mapBackward(dep, bits): for each set result lane j in bits that dep
// covers, the union of dep.lanes[j]; an uncovered j contributes nothing
// here (its conservative demand was added when the record was installed).

// ---- control-flow identity forwarding ------------------------------------
void mergeForwardingEdge(Value src, Value dst) {
  if (src.type != dst.type) {         // complete type equality, including
    addDemand(src, allLanes(src));    // element type and any type encoding;
    return;                           // equal lane counts alone do not prove
  }                                   // identity forwarding
  (a, b) = (find(src), find(dst));
  if (a == b) return;
  Class &A = class(a), &B = class(b);
  A.demand |= B.demand; A.deps += B.deps; A.roots += B.roots;
  unionWith(b -> a);                  // a survives; B's fields move into A
  // Bits each side had not seen yet must cross the merged record set;
  // OR-joining makes rescanning a side's own records harmless.
  work.push({a, demandOf(b) & ~demandOf(a) before the merge});
  work.push({a, demandOf(a) before the merge & ~demandOf(b)});
}

// ---- one op of the def-before-use walk ------------------------------------
void processOp(Operation op) {
  registerProducerResults(op);        // roots, including results with no users

  Set<unsigned> forwarded;            // operand indices a forwarding edge took
  // BranchOpInterface successor operands, RegionBranchOpInterface entry
  // operands, and RegionBranchTerminatorOpInterface yielded operands all
  // reduce to the same pairing of forwarded operands with receivers;
  // forwarded operands whose receiving input is missing, and edges the
  // interfaces fail to enumerate, demand all lanes of their operand.
  for (edge in forwardingEdgesOf(op)) {
    pair each forwarded operand with its receiver by operand index;
    for each pair: mergeForwardingEdge(operand, receiver);
    for each forwarded operand without a receiver:
      addDemand(operand, allLanes(operand));
    forwarded += covered operand indices;
  }

  // One dependency model attempt per trackable vector result.
  for (Result r : op.results where trackableVector) {
    LaneDependencyMap map(numLanes(r));
    if (failed(op.getLaneDependencies(r, map))) {
      // No model for this result: its observation of every vector operand
      // is unknown. A successful model for another result cannot prove
      // which operands this result observes.
      for (Value operand : op.vectorOperands)
        addDemand(operand, allLanes(operand));
      continue;
    }
    for (Value operand : op.vectorOperands) {
      bool fullyCovered = true;
      for (lane j in 0 .. numLanes(r)) {
        if (!map.isCovered(operand, j)) { fullyCovered = false; continue; }
        // A modeled lane outside the operand's own lane count is a model
        // bug, not a covered-empty contribution: treat the pair as
        // uncovered so the conservative fallback applies.
        if (any lane in map.lanes(operand, j) >= numLanes(operand))
          { fullyCovered = false; continue; }
        class(find(r)).deps += {source: operand, lanes: map.lanes(operand, j),
                                covered: true};
      }
      if (!fullyCovered)
        addDemand(operand, allLanes(operand));   // uncovered contribution
    }
    // Demand the result class already accumulated (e.g. recorded before
    // this op was visited) propagates through the new records.
    work.push({find(r), demandOf(find(r))});
  }

  // Direct terminal observations, independent of result models.
  if (op has LaneUsageOpInterface)
    for (Value operand : op.vectorOperands) {
      BitVector used;
      if (failed(op.getUsedLanes(operand, used)))
        used = allLanes(operand);
      addDemand(operand, used);
    }

  // Everything left is an unknown use: the op may observe any operand lane
  // that no interface described. The fallback is skipped only for a fully
  // described op:
  //   - a usage model describes the whole op while no result is a
  //     trackable vector (an untracked result carries no lane demand that
  //     could contradict it);
  //   - dependency attempts describe the whole op when every result was
  //     attempted (all results trackable, at least one result; a failed
  //     attempt is conservative by itself).
  bool described = (op has LaneUsageOpInterface &&
                    no result of op is a trackable vector) ||
                   (op has LaneDependencyOpInterface && op.hasResults() &&
                    every result of op is a trackable vector);
  if (!described)
    for (operand not in forwarded where trackableVector)
      addDemand(operand, allLanes(operand));

  drain();

  // Nested regions are walked in the same def-before-use order; the walk
  // descends into every region unconditionally.
  for (Region region : op.regions)
    walk(region);
}

// ---- tracked-value closure -----------------------------------------------
// A class is tracked when it contains a root, or when one of its dependency
// records has a source in a tracked class (the result is derived from a
// tracked value). One breadth-first pass from the root classes along a
// source->owner adjacency covers chains of any length regardless of the
// order in which classes were numbered.
BitSet finalizeTracking() {
  ownersBySource = for each record, map find(sourceClass) -> owner class;
  queue = root classes;
  return BFS closure of ownersBySource from queue;
}

void analyze(Operation func, Options options) {
  for (Region region : func.regions) walk(region);
  trackedClasses = finalizeTracking();
}
```

The implementation must process forwarding edges, dependency installation, and accumulated demand coherently when classes merge. In particular:

- A use may be visited before its value is connected to a tracked root. The alias class still records the demand; a later merge exposes that demand to every root in the class.
- A class may gain a new dependency after it already has demand. Installing or merging dependencies propagates the existing mask through the new records.
- A dependency may point back into its own alias class through a loop. `addDemand` enqueues only newly set bits, so cycles terminate.
- A derived result with multiple tracked operands has one dependency record per operand. Demand propagates through all of them.
- Edges whose operand and target types differ, or that the control-flow interfaces cannot enumerate, use the all-lanes fallback on the source operand.

Each semantic **contribution** is handled exactly once; classification is not a mutually exclusive final label for an `OpOperand`. Successful maps for all of an op's vector results compose, and direct terminal observations compose with those maps. A successful model for one result never covers the same operand's contribution to another result. If any result model fails or leaves a contribution uncovered (including a contribution whose modeled lanes fall outside the operand), that unknown contribution receives conservative demand even when another result precisely models the same operand. A successfully forwarded branch operand is not also treated as a generic use. OR-joining makes duplicate physical visits harmless, but the implementation must not use one result's coverage to suppress another result's fallback, and must not let a usage model alone suppress the fallback of an op with a trackable vector result.

Properties:

- **Flow-insensitive**: masks union uses over all paths, including nested regions and loop bodies. There is no program-point state.
- **Single ordered IR walk**: the IR is not revisited by a global solver. Demand propagation may revisit alias classes or dependency records when new bits or edges appear, but every class lane changes only from 0 to 1 and propagation stops when no bits change.
- **Conservative defaults**: calls, returns, unknown terminators, undescribed control-flow edges, unknown ops, failed interfaces, uncovered or invalid dependency maps, and usage models on ops with trackable vector results demand all lanes of the relevant operands.
- **Producer-agnostic**: the walk consults only the producer registry to establish roots. With an empty registry nothing is exposed as tracked and every query answers conservatively, although an implementation may still build temporary forwarding state.
- **Precise nested uses**: uses of a tracked value inside nested regions remain ordinary uses. Explicit forwarding into or out of regions is unified only when the control-flow interfaces describe it.
- **Cost**: one ordered IR walk plus near-constant amortized union-find operations and monotone demand propagation — near-linear in the number of operations for a fixed lane width. Demand moves per bit through the dependency records with a bit-vector-sized step, so the propagation cost scales with the lane count; with `E` dependency records, `L` lanes per class, and `W` words per mask, a straightforward implementation has worst-case propagation cost `O(E * L * W)` when edges are rescanned for newly set lanes, in addition to consumer-query and mapping costs. Memory is `O(V + M + C * W)`, where `V` is vector-value bookkeeping, `M` is the stored dependency-map size, and `C` is the number of live alias classes.

## 5. Extension API

### 5.1 Producer registration

The user decides which producers participate by registering them when the analysis is constructed. Registration is per op kind; the callback decides per result.

```
using LaneProducerFn =
    std::function<LogicalResult(OpResult result, BitVector &inactive)>;

class LaneUsageAnalysis {
public:
  struct Options {
    // Registers a producer by op name; the primitive behind the typed form.
    Options &addProducer(StringRef name, LaneProducerFn fn);
    template <typename OpT>
    Options &addProducer(LaneProducerFn fn);
  };
  ...
};
```

Callback contract:

- `inactive` is passed pre-sized (one bit per lane) and all zero; the callback sets the lanes known to hold no meaningful value and returns success. Failure means the result is not a tracked root.
- Leaving `inactive` all zero is always legal and defines the bit-pattern
  view: every produced lane is meaningful and the analysis answers plain
  value-level deadness. A shipped `makeAllLanesMeaningfulProducer()` helper
  registers exactly that.
- The analysis tracks only results of `VectorType` with a statically known shape, whatever the callback returns; callback success on any other type is treated as untracked.
- Registering the same op name twice is an error.

Producers are registered rather than declared through an op interface because which ops are worth tracking is a decision of the analysis client, not a property of the op, and no op or dialect needs to be modified or linked in to be tracked.

#### Example: `vector.transfer_read`

Not built into the analysis; a client that wants it registers it, for example through a helper shipped with the vector-specific code:

```
options.addProducer<vector::TransferReadOp>(
    [](OpResult r, BitVector &inactive) {
      auto read = cast<vector::TransferReadOp>(r.getDefiningOp());
      // Statically known mask: lanes disabled by the mask hold the padding
      // value, not memory contents; report them as inactive. Masks are
      // recognized as arith.constant dense i1 values and
      // vector.constant_mask hyper-rectangles, with result lanes mapped
      // back through the op's permutation_map. Dynamic mask / in_bounds:
      // carry no per-lane information, leave zero.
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

This interface describes demand at a terminal use that is not represented as result-to-operand provenance. Dialects can implement it on their ops or attach it as an external model. Contract: implementations must never under-report — including lanes flowing into results outside the lane domain, such as a scalar reduce result; returning `failure()` is always legal. A usage model suppresses the generic fallback only while the op has no trackable fixed-width vector result: an op with one must additionally cover every result with dependency models, or the fallback conservatively demands all lanes of its vector operands.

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

`LaneDependencyMap` is a library data structure, not an MLIR attribute. For each covered vector operand, it stores one source-lane set per result lane, using the linearization in section 3. Coverage is explicit: a covered empty lane set means "this operand contributes no lanes to that result lane," whereas an uncovered result-lane/operand pair means unknown and receives conservative demand. Both source and destination must have statically known shapes. Modeled lanes are validated when records are installed: a lane outside the operand's own lane count makes the pair uncovered, so a broken model degrades to all-lanes demand instead of silently dropping the lane.

Contract:

- The op must be side-effect-free with respect to the modeled value derivation. If it observes operand lanes independently of the result dependencies, the model must report that direct demand separately or fail. Direct demand is added even when every result dependency model succeeds.
- Dependencies must over-approximate every operand lane that may contribute to each result lane. Under-reporting is invalid.
- A successful model covers only the operands and result lanes it explicitly describes. Any unmodeled observation follows the conservative consumer path.
- Models are attempted independently for every vector result of a multi-result op. A successful model for one result neither covers nor suppresses fallback for another result. Successful maps for different results compose, and every failed or uncovered contribution adds conservative demand.
- Dynamic or unrepresentable mappings return `failure()`. Every vector operand whose contribution to that result is unknown then demands all lanes; by default this is every vector operand of the op. That result receives no provenance from the op, without discarding provenance successfully established for other results.
- Returning `failure()` is always legal. External models allow custom and upstream ops to opt in without modification.

### 5.4 Initial consumer and dependency models

- Elementwise `arith.*` and `math.*` ops with fixed-width vector results: result lane `i` depends on lane `i` of each vector operand with the same shape. Other operand/result shape combinations need an explicit map or use the conservative fallback.
- `vector.extract` with static positions and a fixed-width vector result: dependency map selecting the source sub-block. With a scalar result, terminal demand selects the source lane. Any dynamic position demands all source lanes.
- `vector.extract_strided_slice`: dependency map for lanes inside the slice; the slice may describe fewer dims than the source rank, with trailing source dims passed through unchanged.
- `vector.shuffle`: dependency map following the static mask, including the correct source operand for each result lane; the non-selected operand is covered empty.
- `vector.transpose`: dependency map using the permutation, which must be a bijection.
- `vector.shape_cast`: row-major dependency map when source and result lane counts match.
- `vector.broadcast` with a vector source: dependency map from each result lane to its source lane. A scalar source has no vector provenance to track.
- `vector.transfer_write`: terminal demand for the data operand of a rank-one identity write to a rank-one ranked tensor of the same element type, masked by a matching rank-one `vector.constant_mask [K]`: lanes `[0, K)` may be observed, an upper bound because enabled lanes past the destination extent write nothing. Destination extent and `in_bounds` are unchecked and over-demand stays sound.
- `vector.store`, `vector.reduction`, calls, returns, and unmodeled operations: all lanes of every relevant tracked or potentially tracked vector operand.
- Unknown custom ops: all lanes, with no derived-result provenance. A custom op can recover precision through either interface or an external model.

All coordinate arithmetic in these models validates each dimension before folding to a linear lane: an out-of-range coordinate or permutation fails the model and conservatively demands all lanes instead of aliasing into a valid lane.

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
architecture-neutral. In particular, it must not include HACC target queries,
call `isRegBasedArch()`, or depend on HIVM/HIVMAVE ops. Ascend-specific producer
policies and op models are adapters registered by clients.

### 6.1 Pass infrastructure and analysis construction

The analysis itself is not a pass and does not need a pipeline CLI. A client
that analyzes one function should be a function-anchored
`OperationPass<func::FuncOp>` (rather than a module pass that keeps one analysis
for all functions). A module-anchored client may instead walk each
`func::FuncOp` and directly construct a separate `LaneUsageAnalysis` for it.
Nested device vector functions are ordinary function anchors; any decision to
restrict a client to functions carrying attributes such as
`hivm.vector_function` belongs to that client.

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

MLIR caches analyses by analysis type and anchor operation. Consequently, two
clients with different producer registries must use distinct configured
analysis types or direct construction. Reusing one cached analysis type with
client-specific options would make the result depend on which client ran first.
Options and registered callbacks are immutable for the lifetime of one analysis.
All mutable state is per function and per analysis instance; no mutable global
or process-wide registry is permitted, because function passes may execute in
parallel.

A client already implemented as an HIVM pass keeps its existing pass base and
kernel-kind filtering. That filtering is not part of `LaneUsageAnalysis` and
must not make the generic core HIVM-only.

### 6.2 AscendNPU-IR values and the meaning of a lane

The tracked IR type is MLIR's built-in `VectorType`, with
`hasStaticShape() && !isScalable()`. This includes fixed-width vectors used by
`arith`, `math`, `vector`, and any AscendNPU-IR op that actually returns a
`VectorType`. Element type is irrelevant to the lane algebra. Built-in vectors
do not have dynamic dimensions; `tensor<?x...>` and dynamically shaped memrefs
are different types and are not tracked by this design. Scalable vectors remain
out of scope.

A lane in this analysis is a **logical SSA vector element position**, using the
row-major linearization in section 3. It is not a physical Ascend SIMD register
lane, a byte offset, a UB/L1 address, or a position in a Cube fractal tile. The
256-byte hardware vector width therefore does not determine the mask size; the
`VectorType` element count does.

The following AscendNPU-IR metadata does not change logical lane numbering:

- `#ave.vector_layout` / `#ave.vec_mem_type` packing such as `b8_2vl` or
  `b16_2vl`, and `#ave.func_dist_type` distribution annotations;
- HIVM memory scopes, address spaces, allocation alignment, stride-alignment
  annotations, and multi-buffer annotations;
- ND/NZ, fractal `zN`/`nZ`, shared-memory, or other memref/tensor layouts.

Those attributes may affect an op-specific dependency or consumer model, but
they are not silently reinterpreted by the core. A client that needs physical
register-lane usage must put an explicit logical-to-physical mapping in a
separate adapter and define how packed, sparse, widened, or duplicated physical
lanes map back to logical elements. That is not part of the baseline query API.

Likewise, an HIVM op with "vector" in its name is not automatically a tracked
value producer: many HIVM vector operations consume or produce tensor/memref
state. Such memory values and their aliasing are outside this SSA-vector
analysis. The useful integration points are IR stages that contain actual
`VectorType` SSA values, for example after HFusion vectorization and before or
within the AVE lowering path. Unknown Ascend ops at those stages follow the
same conservative fallback as any other custom op until an external model is
registered.

### 6.3 Framework, lattice, propagation, and transfer-function binding


| Generic design component    | AscendNPU-IR / MLIR binding                                                                                                                                                                                                                                                | Portability boundary                                                     |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| Function analysis           | An analysis anchored at`func::FuncOp`, directly constructed or obtained from `AnalysisManager`                                                                                                                                                                             | MLIR-specific adapter                                                    |
| Ordered IR walk             | An explicit walk of the function's blocks, operations, and nested regions.`walkInDefBeforeUseOrder` in section 4 is conceptual pseudocode, not an assumed MLIR API. Lazy class creation plus late dependency/merge propagation handles uses encountered before provenance. | Replace the walker in an IR adapter; keep graph propagation unchanged    |
| Control-flow discovery      | `BranchOpInterface` for explicit successor operands, `RegionBranchOpInterface` for region entry/exit and region results, and `RegionBranchTerminatorOpInterface` for terminators such as `scf.yield` that supply region successor operands                                 | MLIR interface adapter                                                   |
| Vector shape and lane count | `VectorType::getShape()` and `getNumElements()`, with scalable/dynamic/non-vector rejection                                                                                                                                                                                | Shape/lane-linearization adapter                                         |
| Lattice                     | `llvm::BitVector` per union-find representative; bottom all-zero, join OR, no clearing                                                                                                                                                                                     | Reusable with any fixed-width bitset implementation                      |
| Local worklist              | An explicit queue of alias classes or`(class, newly-set lanes)` work items. Installing a dependency or merging classes enqueues only newly demanded bits. This is local monotone propagation, not an MLIR global dataflow solver.                                          | IR-independent                                                           |
| Ordinary transfer functions | `LaneUsageOpInterface`, `LaneDependencyOpInterface`, and external models registered for upstream or custom ops                                                                                                                                                             | Interface lookup is MLIR-specific; returned maps are generic             |
| Root transfer policy        | The client's`Options` producer registry, keyed in MLIR by op name                                                                                                                                                                                                          | Producer choice is client-specific; registration lookup is MLIR-specific |
| Conservative fallback       | Unknown/failed models add all lanes for the relevant`OpOperand`; calls, returns, and unmodeled memory observations remain conservative                                                                                                                                     | Generic policy                                                           |
| Query storage               | Side tables keyed by`Value` and union-find representatives, owned by the analysis object                                                                                                                                                                                   | Replace`Value` keys with stable IR value IDs in another adapter          |

The design deliberately does **not** instantiate
`mlir::dataflow::SparseBackwardDataFlowAnalysis`. That framework would supply a
global solver and program-point lattices, whereas this design has one
flow-insensitive mask per alias class and a small dependency graph. MLIR's
branch interfaces describe edges; they do not replace the local propagation
algorithm. A future port can reuse the bitset lattice, union/find, dependency
maps, and changed-lane worklist without reusing the MLIR walker or interfaces.

### 6.4 Result ownership, visibility, and invalidation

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

### 6.5 Source and dependency layout in AscendNPU-IR

The preferred placement follows the repository's existing public `Analysis`
headers, cross-dialect `Interfaces`, and `BiShengIRAnalysis` implementation
target rather than putting the reusable core under one dialect:

- `bishengir/include/bishengir/Analysis/LaneUsageAnalysis.h` — public options
  and query API;
- `bishengir/lib/Dialect/Analysis/LaneUsageAnalysis.cpp` and
  `LaneUsageInterfaces.cpp` — the generic algorithm and generated-interface
  definitions, added to `BiShengIRAnalysis`. The lane sources depend only on
  MLIR IR, the control-flow interfaces, and the lane interfaces; the target's
  func/tensor links serve the pre-existing analyses in the same directory.
  `LaneUsageDetail.h` in the same directory holds the trackable-vector and
  lane-count helpers shared by the core and the models. This is the existing
  generic-analysis implementation location; `bishengir/lib/Analysis/` is
  intentionally not used because its current `TritonAscendAnalysis` target
  carries Triton-specific dependencies;
- `bishengir/lib/Dialect/Analysis/LaneUsageModels.cpp` — the initial
  standard-dialect external models and the producer helpers, in a separate
  `BiShengIRLaneUsageModels` library so a client that supplies only custom
  models need not link vector/arith/math;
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

### 6.6 Pipeline and portability boundaries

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

### 6.7 Open integration choices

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

## 8. Testing

### 8.1 Test layers, file layout, and result notation

Use a single C++ GTest suite at
`bishengir/unittests/Analysis/LaneUsageAnalysisTest.cpp`, with the dedicated
`BiShengIRLaneUsageAnalysisTests` target in
`bishengir/unittests/Analysis/CMakeLists.txt`. Do not add lit tests, test-pass
registration, or IR-attribute output.

The suite has two complementary forms:

1. Parse real `arith`, `math`, `vector`, `cf`, and `scf` IR from raw strings with
   `parseSourceString`, construct the analysis on a `func::FuncOp`, and assert
   masks through `getLaneUsage`, `mayBeUsed`, `isTracked`, and
   `isCompletelyUnused`.
2. Attach isolated external interface models to standard `arith` ops in fresh
   `DialectRegistry`/`MLIRContext` instances for multi-result failure, partial
   coverage, and direct-observation contracts. `AnalysisManager` tests use small
   native read-only and mutating passes with explicit MLIR `TypeID`s.

The current suite carries 79 cases in 12 suites. Single-lane samples of the
fixed mapping models were folded into exhaustive per-lane tables during the
review cycle, and composition-level cases (multi-hop chains, union of two
derived branches, repeated forwarding of one value) were removed as
subsumed; the matrices below describe the surviving categories. Malformed-IR
regressions (out-of-range positions and lanes, empty masks, duplicate
permutations, non-bijective or type-mismatched forwarding edges) are built
through the branch/model builders without IR verification and pin the
conservative fallbacks of shipped fixes.

Mask strings are written from left to right as lane 0, lane 1, ..., lane N-1.
Thus `"0100"` on a four-lane vector means that only lane 1 may be used. This is
test-helper notation, independent of `BitVector`'s internal word layout.
Tracked roots expose their inactive-lane-filtered masks. An untracked API
result is checked separately from an all-zero mask: all-zero means tracked and
completely unused, while untracked returns `nullptr`, may use any lane, and is
not completely unused. A typical assertion has the following semantics:

```c++
expectMask(analysis, transferReadResult, "0100");
```

### 8.2 Simple values, scalar operations, and full versus partial use

The following is the canonical partial-use example. The scalar `vector.extract`
is a terminal consumer that selects source lane 1, so the registered root mask
is `"0100"`; the scalar result itself is untracked.

```mlir
func.func @partial(%mem: memref<4xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %mem[%c0], %pad
      : memref<4xf32>, vector<4xf32>
  %e = vector.extract %v[1] : f32 from vector<4xf32>
  return %e : f32
}
// Expected: lane_usage(%v) = 0100; %e is untracked.
```

The simple-case matrix is:


| Input IR                                                                                                                    | Expected result                                                                           |
| --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Function containing only scalar`arith` ops                                                                                  | No tracked values; scalar queries return`untracked`; analysis succeeds with empty storage |
| One registered vector root with no users                                                                                    | Root mask`0000`; `isCompletelyUnused(root)` is true                                       |
| Registered root returned directly from the function                                                                         | Root mask`1111`, because returns demand all lanes                                         |
| Registered root passed to`vector.store`, `vector.reduction`, a memref-destination `vector.transfer_write`, or an unknown op | Root mask`1111`                                                                           |
| Masked rank-one tensor`vector.transfer_write` with `vector.constant_mask [K]`                                               | Lanes`[0, K)` demanded; dynamic masks and every unsupported write shape demand all lanes  |
| One root with scalar extracts of lanes 0 and 3                                                                              | Root mask`1001`; multiple uses union rather than overwrite                                |
| One root,`%d = arith.addf %root, %root : vector<4xf32>`, then scalar extract of `%d[2]`                                     | Root and derived-result masks both`0010`                                                  |
| Same elementwise derived result with no users                                                                               | Root and derived-result masks both`0000`                                                  |
| `vector<2x2xf32>` with scalar extract at `[1, 0]`                                                                           | Mask`0010`, proving row-major lane 2                                                      |
| Rank-0`vector<f32>` returned from the function                                                                              | One-bit mask`1`                                                                           |

Producer-registration tests must additionally cover: an empty registry (all
queries conservative and no tracked values); one producer; producers from two
dialects in one registry; duplicate registration (a fatal configuration error); callback failure (result untracked); callback success on a non-vector
result (still untracked; a scalable result takes the same branch); and an
unregistered op with no tracked
provenance (untracked). Check `getLaneUsage(v) == nullptr`,
`mayBeUsed(v, lane) == true`, and `isCompletelyUnused(v) == false` for
untracked values at the API layer.

For inactive lanes, use a constant mask:

```mlir
%disabled = arith.constant dense<[true, false, true, false]> : vector<4xi1>
%v = vector.transfer_read %mem[%c0], %pad, %disabled
    : memref<4xf32>, vector<4xf32>
return %v : vector<4xf32>
// Internal class demand is 1111; exposed root mask is 1010.
```

Lanes 1 and 3 remain zero in the root's exposed result. A dynamic mask function
argument establishes no inactive lanes, so the same return gives `1111`.
Changing only `in_bounds` also leaves the inactive mask unchanged; add a case
that distinguishes it from the constant execution mask.

Also extract an inactive lane and return its scalar padding value:

```mlir
%e = vector.extract %v[1] : f32 from vector<4xf32>
return %e : f32
// Internal class demand is 0100; exposed meaningful-value root mask is 0000.
// This intentionally does not claim that the padding value is unobservable.
```

This test pins the public `mayBeUsed`/`isCompletelyUnused` contract for tracked
roots: they report meaningful produced-value usage, not observation of padding.

### 8.3 Control flow, loops, and nested regions

**Branches and aliases.** In this example both outgoing edges forward the same
root. One successor extracts lane 1 and the other extracts lane 3, so the root
and both receiving block arguments share mask `0101`.

```mlir
cf.cond_br %cond, ^bb1(%v : vector<4xf32>), ^bb2(%v : vector<4xf32>)
^bb1(%a : vector<4xf32>):
  %x = vector.extract %a[1] : f32 from vector<4xf32>
  return %x : f32
^bb2(%b : vector<4xf32>):
  %y = vector.extract %b[3] : f32 from vector<4xf32>
  return %y : f32
// Expected: lane_usage(%v) = lane_usage(%a) = lane_usage(%b) = 0101.
```

Also test region results from `scf.if`, multiple different tracked roots in
one class, and a use visited before the forwarding edge. If two roots
have different inactive masks, their shared internal demand is identical but
each exposed root mask applies its own filter.

**Loop-carried cycle requiring local fixpoint propagation.** The following loop
forwards `%next` back to `%acc`. The shuffle map rotates lanes, and the result
demands lane 0. Propagation must visit the self-cycle repeatedly: lane 0 demands
lane 3, then lane 2, then lane 1. The final root mask is `1111`; stopping after
one propagation step incorrectly gives `1001` or less.

```mlir
%r = scf.for %iv = %c0 to %n step %c1
    iter_args(%acc = %v) -> (vector<4xf32>) {
  %next = vector.shuffle %acc, %acc [3, 0, 1, 2]
      : vector<4xf32>, vector<4xf32>
  scf.yield %next : vector<4xf32>
}
%e = vector.extract %r[0] : f32 from vector<4xf32>
return %e : f32
// Expected mask sequence on the shared class: 1000 -> 1001 -> 1011 -> 1111.
// Final expected root/acc/next/r mask: 1111. The test must terminate.
```

This is a local dependency-graph fixpoint, not a global IR fixpoint. Add a
straight `scf.for` identity-forwarding case (init, iter_arg, yield, and result),
a derived value carried by a loop, and two mutually dependent loop-carried
classes. Each cycle must reach the same mask independent of demand insertion
order and must not require a hard-coded iteration count.

**Nested and unsupported control flow.** A scalar extract of `%v[2]` inside an
`scf.if` region gives `%v` mask `0010` even when the value is not a region
result. Derived values forwarded into and out of nested regions retain their
provenance. For a test-dialect branch or region-branch op whose interface fails
to enumerate an edge, the source operand mask is `1111`. A type-changing edge
also gives the source `1111`. The required regression uses equal shapes and lane
counts but different element types, such as `vector<4xf32>` forwarded to
`vector<4xi32>`. The C++ regressions construct these defensively through the
branch builder without invoking IR verification, including scalar and
scalable-vector targets whose classes cannot be created. Any non-forwarded
vector operand on the same op still
receives its independent consumer or conservative demand.

### 8.4 Derived values and lane-dependency maps

Test each shipped model against an independently stated lane map, not against a
helper shared with the implementation. At minimum, include:


| Model and demand                                                                                                                            | Expected source result                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Elementwise`arith.addf` with two tracked operands; demand result lane 1                                                                     | Both source masks`0100`; derived mask `0100`                                                                            |
| Static vector-result`vector.extract` of row 1 from `vector<2x2xf32>`; demand subvector lane 1                                               | Source mask`0001` (source lane 3)                                                                                       |
| `extract_strided_slice` with offset 1, size 2, stride 1 from `vector<4xf32>`; demand result lane 1                                          | Source mask`0010` (source lane 2)                                                                                       |
| Two-source`vector.shuffle`; demand a result lane selected from operand 1                                                                    | Only the corresponding operand-1 lane is set; operand 0 remains zero unless otherwise used                              |
| `vector.transpose` of `vector<2x2xf32>`; demand result lane 1                                                                               | Source mask`0010`, because result `[0,1]` depends on source `[1,0]`                                                     |
| `vector.shape_cast` between `vector<2x2xf32>` and `vector<4xf32>`; demand result lane 2                                                     | Source mask`0010` under row-major identity mapping                                                                      |
| Vector-source`vector.broadcast` from `vector<2xf32>` to `vector<2x2xf32>`; demand result `[1,0]`                                            | Source mask`10`                                                                                                         |
| Multi-result test op sharing`%v`: identity dependency succeeds for result 0 but the model for result 1 fails                                | `%v` is `1111` regardless of result 0's coverage; result 0 retains its successful provenance                            |
| Multi-result test op with successful but different maps for both results                                                                    | Demand on each result follows its own map; shared operands receive the union, with no cross-result coverage suppression |
| Test op with a successful identity result map and an independent direct terminal observation of operand lane 2; no result is otherwise used | Source mask`0010`; derived result mask `0000`, proving direct observation is additive                                   |
| Dynamic`vector.extract` position                                                                                                            | All source lanes set                                                                                                    |
| Dependency callback/interface failure                                                                                                       | All relevant existing operands conservatively demanded; no provenance is created through the failed result              |
| Unknown consumer of a derived value                                                                                                         | Derived value and all source lanes reachable through its dependency map demanded                                        |

A successful model must not cause an uncovered vector operand to be skipped.
Construct an op with one modeled operand and one unmodeled vector operand: the
modeled operand follows the map, while the unmodeled operand receives all-lanes
consumer demand. Calls, returns, and unmodeled operations also remain all-lanes
consumers. A deliberately failing external model must produce the same
conservative result as an unknown op.

Exercise both interfaces directly on a test-dialect op. A successful
`LaneUsageOpInterface` model that reports only operand lane 2 produces `0010`;
its failure alternative produces `1111`. A successful external
`LaneDependencyOpInterface` model propagates a selected result lane to the
stated source lane, while its failure alternative demands all existing source
lanes and creates no result provenance. Repeat an inactive-lane root through
both a derived op and a control-flow alias: internal demand propagates normally,
but the root's exposed inactive bits remain zero.

For robustness, malformed attributes built without verification (an extract
position past a dimension, a duplicate transpose permutation, an empty
shuffle mask on a 0-D result, a modeled lane past the operand) must make the
model fail and the analysis demand all lanes.

For precision, run every fixed-size mapping model with each single result lane
demanded in turn. Compare the complete source mask to a table or simple
independent reference formula. This catches transposed bit order, incorrect
row-major linearization, and accidentally selecting the wrong shuffle operand.
The analysis cannot prove that an arbitrary third-party model never
under-reports; correctness of each shipped model is established by these
model-specific tests and the interface contract.

### 8.5 Edge cases and conservative behavior


| Category                         | Concrete input and expected result                                                                                                                                          |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dead values                      | Unused registered roots and unused derived vector results have all-zero masks                                                                                               |
| Unreachable code                 | A syntactic use in an unreachable block still contributes demand; this flow-insensitive design performs no reachability refinement                                          |
| Multiple-root alias class        | All roots see shared internal demand, while exposed inactive-lane filtering remains root-specific                                                                           |
| Zero-result dependency interface | A pure zero-result op with only`LaneDependencyOpInterface` still demands all vector operands because no result model was attempted                                          |
| Scalable vector result           | A producer result of scalable vector type is untracked even if its callback succeeds; the same callback branch as any other non-trackable result                            |
| Dynamic non-vector shape         | `tensor<?xf32>` and dynamic memrefs are untracked. A `vector.transfer_read` from `memref<?xf32>` still has a static vector result and may be tracked                        |
| Memory aliasing                  | Memref/tensor aliasing is not solved. An unknown op that observes a tracked vector operand still conservatively demands its lanes; no claims are made about memory contents |
| Non-forwarded operand            | A partially successful control-flow/dependency model does not suppress normal conservative handling of other operands                                                       |
| Empty producer registry          | No value is exposed as tracked; all`mayBeUsed` queries return true                                                                                                          |
| No users versus untracked        | No-user tracked root is`0000`; untracked root prints `untracked` and is not reported completely unused                                                                      |

### 8.6 Correctness invariants and analysis lifetime

State test oracles precisely. Let `G(v)` be the exact flow-insensitive may-use
set under the semantics in section 3, let `M(v)` be the computed mask, and let
`R(v)` be a stated conservative reference approximation (for example, all lanes
for every tracked root).

- **Soundness:** `G(v) ⊆ M(v)`. A zero bit proves non-use; tests must never
  accept clearing a lane demanded by the independent oracle. For producer
  inactive lanes, `G` uses that producer's defined "meaningful produced value"
  semantics rather than treating padding as memory-derived data.
- **Precision relative to a reference:** `G(v) ⊆ M(v) ⊆ R(v)`. "No less precise
  than the reference" means a subset of its may-use bits, not a subset of exact
  ground truth. In fully modeled examples, the stronger expectation is exact
  equality to the listed mask. Unknown cases without producer-specific
  inactive filtering intentionally equal the all-lanes conservative reference;
  exposed inactive-root masks may be smaller by design.
- **Monotonicity:** within one run, every class mask is nondecreasing; adding a
  consumer, forwarding edge, or dependency can only add bits. API tests run a
  baseline and an extended IR/use sequence and assert that every baseline mask
  is a subset of the corresponding extended mask. Reordering equivalent demand
  insertions must not change the fixed point.
- **Termination:** self-cycles, mutual loop cycles, and a dependency installed
  after demand all terminate because work is enqueued only for newly set bits.
  Tests assert the final mask and completion under the normal lit/unit-test
  timeout, not a particular number of worklist iterations.
- **Determinism:** the result is a pure function of (IR, options): inserting
  equivalent demand in a different op order gives identical masks, and two
  configured analysis types answer independently. Parallel function-pass
  execution must not share mutable analysis state.
- **Conservative queries:** untracked values return no mask pointer, may use any
  lane, and are not completely unused.

Analysis-lifetime tests use a configured analysis with a construction counter
in the test harness:

1. Two consecutive genuinely read-only passes preserve the analysis; the second
   observes the same instance and the counter remains one.
2. An intervening pass that rewrites an op or value and does not preserve the
   analysis causes the next client to reconstruct it; the counter becomes two
   and queries use the new `Value` objects.
3. Directly constructed analyses are not found through `getCachedAnalysis`, and
   two configured analysis types with different producer registries coexist
   without contaminating each other's results.

### 8.7 Invocation and acceptance criteria

Build and run only the focused GTest target from the repository root:

```
cmake --build build --target BiShengIRLaneUsageAnalysisTests -j2
build/tools/bishengir/bishengir/unittests/Analysis/BiShengIRLaneUsageAnalysisTests
```

These tests require compiler libraries only, not an NPU or `hivmc-a5`. If both A3
and A5 build configurations are maintained, the same target-independent suite
should pass in both when those builds are requested. Full `check-bishengir` or
`check-mlir` runs remain subject to the repository's explicit-request policy;
`check-mlir` is additionally relevant only if LLVM/MLIR submodule behavior is
changed, which this design does not require.

The implementation is complete only when:

- every category in sections 8.2–8.6 has at least one required test, including
  the loop-cycle fixpoint, unknown-op fallback, inactive-lane filtering,
  untracked-query contract, and invalidation/reconstruction case;
- every initial model in section 5.4 has exact single-lane mapping coverage and
  a dynamic/failed-model fallback test where applicable;
- all focused GTest cases pass with no crashes, hangs, stale queries,
  nondeterministic masks, or IR mutation by the query-only analysis;
- the core builds without linking HACC/HIVM/HIVMAVE, demonstrating the stated
  dependency boundary; and
- any full suites explicitly requested for the integration have no new
  failures relative to the stated baseline.
