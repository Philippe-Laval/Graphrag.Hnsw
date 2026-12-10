# HNSW with a Write-Ahead Log (WAL)

Design note: adding a Write-Ahead Log to `HnswIndex<T>` / `CrashSafeHnswStore<T>`.

## 1. Why a WAL?

HNSW (Hierarchical Navigable Small World) is a multi-layer graph that lives in RAM. Rewriting the whole
graph for every mutation is expensive. A WAL provides durability and cheap writes:

- **Durability**: a mutation is appended to the log on disk *before* it is acknowledged.
- **Fast writes**: appending sequentially is much cheaper than serializing the whole graph.
- **Crash recovery**: at startup, load the last snapshot and replay the log entries that are newer than it.

## 2. Current state of the code

Today, durability is obtained by **copy-on-write snapshots**, not by a log:

| Component | Behavior |
|---|---|
| `CrashSafeHnswStore<T>` | Clone current generation, mutate the clone, persist the full snapshot, atomically publish (`Interlocked.Exchange`). Single writer (`SemaphoreSlim`), lock-free readers via `SnapshotLease`. |
| `HnswIndex<T>.Save/Load` | Binary format with magic header, version, CRC-32, `HnswLoadLimits` (see `FILE_FORMAT.md`). |
| `RecoveryAtStartup.ResolveSnapshotPath` | Restores the `.backup` file if the primary snapshot is missing. |
| `HnswBulkBuilder` | Build once, save once, publish atomically. |

Consequences:

- **Write amplification**: every `AddAsync` / `DeleteAsync` / `RestoreAsync` clones and rewrites the whole index
  (O(N) per mutation). `ApplyBatchAsync` mitigates this but does not remove it.
- Recovery is limited to the last published snapshot.

The WAL replaces the per-mutation snapshot with an O(1) append, and moves the full snapshot to a periodic checkpoint.

## 3. Write flow

1. **Receive** the mutation (`Add`, `Delete`, `Restore`).
2. **Acquire** the writer gate (existing `_writerGate`), so log order equals apply order.
3. **Append** a record to the WAL and flush according to the durability policy (section 5).
4. **Apply** the mutation to the in-memory HNSW graph.
5. **Acknowledge** the caller.
6. **Checkpoint** periodically: save a snapshot, record the last covered LSN, then truncate the WAL.

> Important: a failed step 3 must fail the mutation *without* touching the graph. A failed step 4 after a
> successful step 3 must be deterministic on replay (see section 6).

## 4. Proposed WAL record format

Follow the conventions already used in `FILE_FORMAT.md`: little-endian, explicit version, CRC-32 (`Crc32.cs`),
defensive limits (`HnswLoadLimits`).

File header:

```
8 bytes   Magic: "HNSWWAL\0"
UInt32    WAL format version
UInt32    Feature flags
UInt64    Base LSN (first LSN expected in this segment)
UInt32    CRC-32 of the header
```

Record (repeated):

```
UInt32    Payload length
UInt64    LSN (monotonic log sequence number)
Byte      Operation type: 1 = Add, 2 = Delete, 3 = Restore
Int32     Node ID (Add: the ID assigned by the index; others: the target)
Byte[]    Payload (Add only: encoded value via IHnswValueCodec<T>, then dimensions + float[] vector)
UInt32    CRC-32 of length, LSN, type and payload
```

Design points:

- **Log the raw input vector** (before `IVectorPreprocessor`) so replay goes through the same code path and
  stays consistent if the preprocessor changes.
- **Determinism**: the index persists the PRNG state (`RandomSeed`, PRNG state in the snapshot). Replay must start
  from the exact snapshot state so that levels and node IDs are reproduced. Log the assigned node ID and verify it
  during replay; a mismatch means corruption.
- **Idempotency**: each record carries an LSN; the snapshot stores the last applied LSN, and replay skips
  records with `LSN <= snapshotLsn`.
- Add a **new snapshot format version** (v3) storing the last applied LSN. Do not reinterpret old fields; provide a
  version-specific reader as required by the note in `FILE_FORMAT.md`.

## 5. Durability policy

Make it configurable (for example in `HnswOptions` or a dedicated `WalOptions`):

| Mode | Behavior | Trade-off |
|---|---|---|
| `Always` | `FlushToDisk` (fsync) on every record | Safest, slowest |
| `Group` | One fsync for several concurrent writers (group commit) | Good default |
| `Interval` | fsync every N ms | May lose the last N ms on power loss |

Also configure: maximum segment size, checkpoint trigger (record count, WAL size, elapsed time), and the
number of segments kept.

## 6. Recovery at startup

Extend `RecoveryAtStartup.ResolveSnapshotPath`:

1. Resolve the snapshot (primary, or `.backup` fallback as today).
2. Load it and read its last applied LSN.
3. Open the WAL segments in LSN order and replay records with `LSN > snapshotLsn`.
4. Stop at the first record with an invalid CRC or a truncated tail: this is a **torn write** from a crash.
   Truncate the log at that point and log a warning. A bad CRC in the *middle* of the log (valid records after it)
   is real corruption: fail loudly instead of silently dropping data.
5. Only then accept reads and writes.

## 7. Checkpointing

1. Under the writer gate, clone the current generation (already supported via `CloneIndex`).
2. Release the gate; save the snapshot to a temporary file, then replace atomically (existing
   save-to-temp-then-replace logic), storing the last covered LSN.
3. Rotate to a new WAL segment *before* the checkpoint so writers are never blocked by the snapshot I/O.
4. Delete the segments fully covered by the snapshot only after the snapshot is durable.

Crash at any point must leave either (old snapshot + full WAL) or (new snapshot + remaining WAL), both of which
recover to the same state.

## 8. Integration with the existing design

- Keep the **copy-on-write generations for readers**: the WAL changes how writes become durable, not how readers
  see data. With a WAL the in-memory graph can be mutated in place under an exclusive lock, or still cloned per
  batch; benchmark both before choosing, since the clone is O(N).
- Keep `ApplyBatchAsync` semantics: a batch is **one atomic WAL unit** (begin/commit markers or a single batched
  record), so a crash never replays half a batch.
- Logging must use `ILogger<T>` (Serilog through DI), never `Serilog.Log` statics, and nothing on stdout.
- `ShardedHnswIndex` / `InProcessHnswShard`: use **one WAL per shard**, with independent LSNs and checkpoints.
- Honor `HnswLoadLimits` when reading WAL records (maximum payload length, vector dimensions) to protect against
  damaged files.

## 9. Testing checklist

- Crash injection after each step (append, apply, snapshot write, rename, segment delete) and verify the
  recovered state equals the expected state.
- Torn-tail record (truncated at every byte offset) is discarded; mid-log corruption is reported.
- Replay is idempotent (replay twice gives the same graph, same node IDs, same search results).
- Recall benchmark (`HnswRecallBenchmark`) gives the same results before and after recovery.
- Throughput comparison: snapshot-per-mutation versus WAL for each durability mode.

## 10. Open questions and recommended practices

### 10.1 Is the single-writer model enough, or is group commit needed at the start?

**Recommendation: keep the single writer, but design the WAL append API so group commit can be added later.**

- The single writer (`_writerGate`) gives a total order of mutations, which is what makes LSNs, node IDs and PRNG
  state deterministic on replay. Do not give that up.
- The real cost is not the single writer, it is one `fsync` per mutation (typically 0.1 to 10 ms). Group commit
  removes that cost without changing the ordering model: several callers enqueue records, one flusher writes them,
  calls `fsync` once, then completes all the waiting callers.
- Start with `Always` mode (simple, correct) and measure. Introduce group commit only if the benchmark shows that
  `fsync` latency is the bottleneck.
- To keep that door open now: make the append method asynchronous (`ValueTask<ulong>` returning the LSN), and
  separate "append to buffer" from "wait until durable".
- Ordering rule with group commit: a caller must only be acknowledged after its record is durable, and in-memory
  visibility must follow LSN order.

### 10.2 In-place mutation under a lock versus clone-per-batch

**Recommendation: measure first; prefer clone-per-batch while indexes are small or writes are batched, and move to
in-place mutation only when the O(N) clone dominates.**

| Criterion | Clone-per-batch (current) | In-place under lock |
|---|---|---|
| Reader impact | None, readers use an immutable generation | Readers blocked or need a reader-writer lock |
| Write cost | O(N) per batch (clone) | O(log N) per insert |
| Failure safety | Excellent: a failed mutation is discarded with the clone | Hard: a failure mid-insert can leave the graph half-linked |
| Memory | Up to 2x the index during a write | 1x |
| Complexity | Already implemented | New concurrency code and invariants |

Good practices if moving to in-place mutation:

- HNSW insertion modifies many neighbor lists, so a failure in the middle is hard to roll back. Either make the
  insertion non-throwing after validation, or treat any failure as fatal and rebuild from snapshot plus WAL.
- Validate everything (dimensions, NaN or infinity, codec encoding) **before** writing the WAL record and before
  touching the graph, so replay can never fail on a record that was accepted.
- Use a reader-writer scheme with short critical sections, or versioned adjacency lists, rather than a global lock
  held during the whole insertion.
- A middle path: clone once, then apply many WAL records to it (batch), and publish. This amortizes the O(N) clone
  over the batch size, and is the lowest-risk option.
- Decide with the benchmark: ingestion throughput, p99 search latency during writes, and peak memory, for
  representative index sizes.

### 10.3 Should compaction / rebuild (`HnswRebuildResult`) be a checkpoint trigger?

**Recommendation: yes, a rebuild should always end with a checkpoint, but it should not be the only trigger.**

- A rebuild changes the graph structure completely (node IDs may be reassigned, deleted nodes removed). Old WAL
  records refer to the old IDs and are meaningless against the rebuilt graph, so replaying them is wrong.
- Therefore: after a successful rebuild, write a snapshot that records the LSN of the rebuild, and discard the older
  WAL segments only once that snapshot is durable. Alternatively, log a `Rebuild` marker record and let replay
  re-run it deterministically (more complex, avoid unless needed).
- Never publish a rebuilt graph that is not covered by a durable snapshot: a crash would then recover the pre-rebuild
  snapshot plus a WAL that no longer matches it. The snapshot is the atomic switch (existing save-to-temp-then-replace).
- Keep the other checkpoint triggers (WAL size, record count, elapsed time) so recovery time stays bounded. A common
  target is to keep replay time within a few seconds.
- Run the rebuild in the background on a clone, queue the mutations that arrive meanwhile, and replay them onto the
  rebuilt graph before publishing, or reject the rebuild if too many arrived.

### 10.4 General practices

- Write the decision, the benchmark numbers and the date next to each answer once they are known.
- Prefer the simplest correct option first (single writer, `Always` durability, clone-per-batch), then optimize
  against measured bottlenecks.
- Every optimization must keep the crash-injection and idempotent-replay tests from section 9 green.

## 11. Is a "WAL only" solution better? What does `CrashSafeHnswStore` add?

**Short answer:** a "WAL only" design is not better than the snapshot + WAL design described above, except for very
small indexes. `CrashSafeHnswStore<T>` still adds value, but not what the WAL solves.

### 11.1 Why "WAL only" is not enough

- **Very slow recovery.** Without snapshots, the whole log history must be replayed. Replaying an `Add` means
  searching neighbors and rebuilding links again, roughly O(N log N) for N vectors, whereas loading a snapshot is
  mostly sequential binary reading.
- **Unbounded log.** Without checkpoints the WAL grows forever, including deleted vectors and obsolete operations.
- **Fragile replay.** It depends on fully deterministic construction (PRNG, ordering, node IDs). A bug or a change of
  HNSW parameters (`M`, `EfConstruction`) can make the whole log unusable. A snapshot stores the resulting state, so
  it is robust to that.
- **No compaction or rebuild.** A rebuild (`HnswRebuildResult`) changes the graph structure, so older records become
  invalid. A snapshot is needed anyway as the switch point.

"WAL only" can be acceptable for a small index or a prototype where rebuilding time is negligible. In production,
serious systems combine a WAL with snapshots.

### 11.2 What `CrashSafeHnswStore<T>` adds

Kept with a WAL (the WAL does not replace them):

- **Lock-free reads** on immutable generations (`SnapshotLease`, `Interlocked.Exchange`) with read consistency.
- **Batch atomicity** (`ApplyBatchAsync`): everything is published or nothing is.
- **Safe atomic publication** of the snapshot (temporary file then replace), with recovery through
  `RecoveryAtStartup`.
- **Single writer** (`_writerGate`), which gives the total order required by LSNs.
- **Free rollback**: a failed mutation is discarded with the clone and never corrupts the published graph.

Not provided:

- **Cheap writes.** Each mutation clones and rewrites the whole index, O(N) per operation.
- **Fine-grained durability.** Only the last published snapshot is recovered, not newer mutations.

### 11.3 Conclusion

The WAL fixes exactly the two weaknesses of `CrashSafeHnswStore<T>` (write cost and recovery granularity). It does
not make the class obsolete. Keep it as the read, publication and checkpoint layer, and add the WAL append and the
startup replay on top of it, as described in section 8.

## 12. Implementation plan and progress

Legend: `[ ]` todo, `[~]` in progress, `[x]` done.

### 12.1 Decisions taken for the first implementation

- **Clone-per-batch is kept** (section 10.2): a transaction is applied to the unpublished clone, then appended to the
  WAL, then published. A failed mutation is never logged and never visible. In-place mutation stays a follow-up.
- **Durability modes implemented**: `Always` and `Interval`. Group commit is deferred (section 10.1); the append API is
  already batch-oriented so it can be added later.
- **No snapshot format change (no v4).** Replay idempotency is state-based instead of LSN-based: an `Add` whose node ID
  already exists in the loaded snapshot is skipped, and `Delete` / `Restore` are set-state operations that converge
  when replayed. This avoids touching the `Save` / `Load` format. LSNs are still written to the log for ordering and
  diagnostics.
- **A batch is one atomic WAL unit**: its records are followed by a `Commit` record. Records without a trailing
  `Commit` are discarded at recovery.
- **Torn tail vs corruption**: a truncated or bad-CRC record at the very end of the last segment is truncated. A bad
  record followed by more data, or any bad record in a non-last segment, throws `InvalidDataException`.
- **Checkpoint** runs under the writer gate for now (simple and safe). Order: durable snapshot, then rotate, then delete
  older segments. Releasing the gate during snapshot I/O (section 7) is a follow-up.
- The public `ApplyBatchAsync(Action<HnswIndex<T>>)` cannot be logged, so it throws `NotSupportedException` when the
  WAL is enabled. A new `ApplyTransactionAsync(Action<HnswMutationBatch<T>>)` records the operations.

### 12.2 Steps

- [x] 1. Add `WalOptions` and `WalDurabilityMode` (`Wal\WalOptions.cs`).
- [x] 2. Add `WalOperation` and `WalRecord` (`Wal\WalRecord.cs`).
- [x] 3. Add `HnswWriteAheadLog` (segments, append with CRC, recovery scan, torn-tail repair, rotate, delete) (`Wal\HnswWriteAheadLog.cs`).
- [x] 4. Add `HnswMutationBatch<T>` that applies and records operations (`Wal\HnswMutationBatch.cs`).
- [x] 5. Integrate the WAL in `CrashSafeHnswStore<T>`: optional `WalOptions`, open + replay, append before publish.
- [x] 6. Add checkpointing (record-count trigger, explicit `CheckpointAsync`, checkpoint after replay) and dispose of the WAL.
- [x] 7. Add unit tests (`GraphRag.Hnsw6.Tests\WriteAheadLogTests.cs`): round trip, replay, torn tail, corruption, batch atomicity, checkpoint, idempotent replay.
- [x] 8. Build and run the whole test project (432 tests; all WAL tests pass; `HnswBulkBuilderTests.TestAddingDocuments` is flaky only under parallel runs because it shares `data/documents.hnsw`, unrelated to the WAL).
- [x] 9. Update this document. Not yet done (follow-ups): group commit, in-place mutation, releasing the writer gate during checkpoint I/O, one WAL per shard, throughput benchmark, crash-injection tests after each step.

- Is the single-writer model enough, or is group commit needed at the start?
- In-place mutation under a lock versus clone-per-batch for the in-memory graph.
- Should `Compact` / rebuild (`HnswRebuildResult`) be a checkpoint trigger?

## 13. One WAL per shard (`ShardedHnswIndex` / `InProcessHnswShard`)

### 13.1 Starting point

`InProcessHnswShard<T>` wrapped a bare in-memory `HnswIndex<T>` (optional manual `Save`), so shards were not
crash-safe and had no WAL, LSN or checkpoint.

### 13.2 Decisions

| Decision | Choice | Why |
|---|---|---|
| Where durability lives | New `CrashSafeHnswShard<T>` implementing `IHnswShard<T>`, wrapping a `CrashSafeHnswStore<T>` | Reuses the tested snapshot + WAL + recovery code; no duplicated durability logic. `InProcessHnswShard<T>` is left unchanged (still useful for volatile or bulk-built shards). |
| WAL granularity | One store per shard, so one WAL per shard | Each `HnswWriteAheadLog` already owns its LSN sequence and segments: LSNs are independent per shard by construction. |
| Layout on disk | `<root>/<shard-name>/index.hnsw` and `<root>/<shard-name>/index.hnsw.wal/` | A shard is self-contained and can be backed up, moved or rebuilt alone. Shard names are validated as safe single path segments. |
| Checkpoints | Independent per shard: threshold from `WalOptions.CheckpointRecordCount` counted per shard, and `SaveAsync` maps to `CheckpointAsync` | A hot shard checkpoints without stalling the others; `ShardedHnswIndex.SaveAsync` simply checkpoints every shard. |
| Recovery | Each shard calls `RecoveryAtStartup.ResolveSnapshotPath(path, walOptions)` before opening | Same torn-tail / mid-log corruption rules per shard. A corrupt shard fails loudly with its own exception, and the result is exposed through `Recovery`. |
| Routing and ids | Unchanged (`StableHashShardRouter`, `ShardedNodeId`) | The shard count and names must stay stable between restarts, otherwise keys route to a different shard. Documented, not enforced. |
| No cross-shard atomicity | Each mutation touches exactly one shard | A single-key write is atomic in its shard WAL; there is no distributed transaction, so no global LSN or two-phase commit is needed. |
| Factory | `CrashSafeHnswShard<T>.OpenOrCreate(rootDirectory, name, ..., walOptions)` | Mirrors `CrashSafeHnswStore<T>.OpenOrCreate`. |

### 13.3 Limits

- Changing the number of shards requires a rebuild (existing limitation of hash routing).
- Recovery of shards is sequential in the caller's startup code; it can be parallelised by the host.

### 13.4 Steps

- [x] 1. Document the decisions (this section).
- [x] 2. Add `Sharding\CrashSafeHnswShard.cs`.
- [x] 3. Add tests: persistence per shard, independent WALs/LSNs and checkpoints, recovery with a torn tail in one shard, end-to-end through `ShardedHnswIndex`.
- [x] 4. Build and run the tests.
