# Persistent Metadata Cache Design (rocksdb-backed stripe mirror)

Status: RFC / design proposal
Scope: `mooncake-store` C++ master metadata layer
Related: [Metadata Management](metadata-management.md), [Multi-tenant admin control plane](multi-tenant-admin-control-plane.md)

> This document is a design proposal, not a merged change. It targets the
> `mooncake-store` C++ master only; the Rust store-rs metadata backend
> (`mooncake-store-rs-metadata`) is out of scope.

## 1. Motivation

The primary master holds all object metadata **entirely in memory** today
(`docs/source/design/store/metadata-management.md`). The in-memory authority is
`route::ObjectRoute` (`mooncake-store/include/metadata/object_route.h`): a
1024-stripe sharded `unordered_map<string, KeySlot>` keyed by object key, one
per tenant (`metadata::Namespace`, `metadata/namespace.h:57`). On a master
process crash, the in-memory route is lost; recovery relies on the HA path —
a standby replays the OpLog from etcd/redis into a `StandbyMetadataStore`, and
on promotion lifts entries back into a fresh `ObjectRoute`
(`master_service.cpp` `RestoreFromStandbyState` / `PublishRestoredObjects`).

That recovery path is only available when HA + OpLog is enabled
(`enable_ha_ && enable_oplog_`). A single-node master (HA off) has **no local
durability** for its metadata: a restart drops every key.

This design adds a **local-disk persistent layer** that:

1. Introduces a new in-memory metadata structure **isomorphic to the existing
   stripe map** (same stripe layout, same `KeySlot`/`Record`/`Guard`/`Cursor`
   model), backed by a local rocksdb file.
2. Keeps both structures live so that **all retrieval and traversal consider
   both**.
3. Persists every add/remove to rocksdb while retaining a **bounded in-memory
   cache**, and provides a **lift** mechanism that pages a key back from
   rocksdb into memory on demand.

The new structure is a **second-level cache** over the **same key space** as
the existing `ObjectRoute`: a given key lives in at most one of the two
structures at a time (the hot one in `ObjectRoute`, the cold/evicted one in the
persistent cache). rocksdb is the durable backing store for the new structure
only and runs **in parallel** to the existing OpLog/HA (etcd/redis) path; it
does not replace it.

## 2. Current architecture recap

```
MasterService
 └─ metadata::NamespaceTable namespaces_            (namespace_table.h:42)
     └─ metadata::Namespace  (per tenant)           (namespace.h:37)
          ├─ route::ObjectRoute objects             (namespace.h:57)  ← hot authority
          │    ├─ std::array<Stripe, 1024> stripes_  (object_route.h:518)
          │    │    └─ SlotMap = unordered_map<string, KeySlot>
          │    │         └─ KeySlot { mutex_, record_(ObjectMetadata+ObjectState), owner_ }
          │    └─ GroupIndex groups_                (group_index.h:39, StripedGroupIndex<64>)
          ├─ std::array<InFlightStripe, 64> in_flight_   (namespace.h:187)
          └─ std::unique_ptr<EvictionIndex> eviction_index_
```

Key facts established by code reading (file:line in `mooncake-store/`):

- **In-memory authority**: `ObjectRoute` is the sole source of truth for
  key→ObjectMetadata. `kStripeCount = 1024` (`object_route.h:383`). Each
  publication gets a `Generation` (`object_route.h:804` `PublishLocked`).
- **Observer, not persister**: `Namespace : private route::RouteObserver`
  (`namespace.h:37`). `OnWriteRelease` (`namespace.h:122`) only syncs the
  in-flight list + eviction index + policy. It writes nothing durable.
- **Persistence is explicit, separate**: `MasterService` appends OpLog entries
  via `OrderedOpLogWriter` (`AppendReservedOpLogWithDurableFinalize`,
  `AppendOpLogVisibleBeforeDurable`, at `master_service.cpp:319,2258,2691,4461,
  4650,5703,5812,5905,...`). OpLog writes finalize to an `HaKvBackend`
  (etcd or redis, `ha/kv/ha_kv_backend_factory.cpp`). `OpLogEntry` types are
  `PUT_END/PUT_REVOKE/REMOVE/...` (`ha/oplog/oplog_types.h:14`).
- **`MetadataStore` interface** (`include/metadata_store.h`) is **standby-only**.
  `StandbyMetadataStore` (`src/ha/standby_metadata_store.cpp`) is an in-memory
  `unordered_map<tenant, unordered_map<key, StandbyObjectMetadata>>`. The
  primary never touches it.
- **rocksdb is absent**: grep across CMake/Cargo/.cpp/.rs finds no rocksdb
  dependency. The only mentions are comments citing the RocksDB `Status` class
  design (`mooncake-transfer-engine/.../status.h:15`) and a write-stall
  analogy (`mooncake-store-rs-client/cold_tier_state.rs:216`).
- **Traversal sites** (all in `src/master_service.cpp` unless noted):
  - `ReadCursor()` scans: lines `1447` (WriteCursor), `2655`, `2794`, `3215`
    (`GetAllKeys`), `4846`, `7594` (`RemoveTenantObjects`), `10300` (eviction
    round), `11389`/`11518` (drain).
  - `GroupMembers`: `1869` (`GetGroupMemberKeys`), `1892`.
  - Cross-tenant: `namespaces_.Visit` at `2282` (`VisitNamespaces`), `1773`.
- **Restore (the closest existing "lift")**: `PublishRestoredObjects`
  (`master_service.cpp` ~3725) re-publishes restored entries into the
  `ObjectRoute` via `MetadataAccessorRW::Publish`; `RebuildGroupState()`
  (`object_route.h:844`) is a full in-memory index rebuild (currently dead
  code — zero call sites; groups are rebuilt implicitly as objects are
  re-published). The true disk→memory lift is snapshot bootstrap:
  `batch_oplog_snapshot_provider.cpp:319` decodes chunks then replays the
  OpLog suffix.

## 3. Design

### 3.1 New structure: `PersistentObjectRoute`

A new header `mooncake-store/include/metadata/object_route_persistent.h`
defines `route::PersistentObjectRoute`, **isomorphic to `ObjectRoute`**:

- Same `Stripe { mutable std::shared_mutex lock; SlotMap slots; }` layout,
  same `kStripeCount = 1024`, same `KeySlot` / `Record{generation, metadata,
  state}` / `SlotHandle` / `Guard` / `Cursor` types (reused, not duplicated,
  via shared templates — see 3.6).
- Same `Publish`/`TearDown`/`Read`/`Write`/`WriteKey`/`Contains`/`ObjectCount`
  surface so callers see a uniform interface.
- **Same key space** as `ObjectRoute`: a key resides in exactly one of the two
  structures. A key is "hot" while it lives in `ObjectRoute`; it migrates to
  `PersistentObjectRoute` only when evicted from the hot cache (or when lifted
  the other way on demand).

The two structures together form a two-level cache for one tenant's key space:

```
hot (authoritative, existing)        cold (persistent-backed, new)
┌─────────────────────┐              ┌─────────────────────┐
│ ObjectRoute         │   evict      │ PersistentObjectRoute│
│  stripes_[1024]     │ ───────────► │  stripes_[1024]     │ ──► rocksdb
│  (memory only)      │  ◄────────── │  (bounded cache +   │
│                     │    lift      │   rocksdb backing)  │
└─────────────────────┘              └─────────────────────┘
        ▲                                                      │
        │ lift (hot promotion)                                 │
        └──────────────────────────────────────────────────────┘
                 (optional: warm a key fully back to hot)
```

> Decision (confirmed with the requester): **same key space, two-level
> cache**. A key is in at most one structure at a time, so traversal union
> needs no per-key de-duplication — only that both maps are walked.

### 3.2 rocksdb integration

- **Build**: `mooncake-store/CMakeLists.txt` gains an opt-in
  `STORE_USE_ROCKSDB` option mirroring the existing `STORE_USE_ETCD` /
  `STORE_USE_REDIS` pattern (`CMakeLists.txt:38,57`). When on, link
  `rocksdb` (system package or FetchContent) and compile the new sources.
  `dependencies.sh` gains an install step for `librocksdb-dev`.
- **Ownership**: one rocksdb `DB*` per master process (not per tenant) at
  `MasterService`, e.g. `std::unique_ptr<rocksdb::DB> local_metadata_db_`,
  opened against a configured directory (reuse the existing
  `root filesystem directory for persistent storage` field,
  `master_service.h:2213`, suffixed `/metadata`).
- **Column family**: a single column family `object_metadata` keyed by
  `tenant_id || '\0' || user_key`; value is the struct_pack-serialized
  `MetadataPayload` (the same struct already used for OpLog,
  `metadata_store.h` `MetadataPayload`/`ToStandbyMetadata`). Reusing the
  existing serializer keeps the on-disk format aligned with the OpLog payload
  format and avoids a second serialization path.

### 3.3 Write-through: add / remove

The new structure writes through to rocksdb at its own publish/teardown, in
addition to mutating its in-memory stripe map:

```
PersistentObjectRoute::PublishLocked(slot, ...):
  1. build Record in slot (in-memory)            // same as ObjectRoute
  2. rocksdb Put(tenant||key, Serialize(metadata))   // durable
  3. on Put failure: rollback the in-memory record and return an error
     (do NOT leave the stripe map and rocksdb disagreeing)

PersistentObjectRoute::TearDownLocked(slot):
  1. rocksdb Delete(tenant||key)                     // durable
  2. clear the in-memory record                      // same as ObjectRoute
```

Write-through (not write-back) is chosen so the in-memory cache and rocksdb
agree after every operation; crash recovery reads rocksdb as the source of
truth. The write-through cost is one rocksdb Put per publish — acceptable
because publishes are not the hottest path (reads are). If write amplification
becomes a concern, a write-back + periodic flush variant can be added later
behind the same interface.

**Relation to OpLog/HA (out of the write-through path)**: rocksdb persistence
is local to the new structure and runs **in parallel** to the existing
OpLog→etcd/redis path. The existing `ObjectRoute` publish path and its
`OnWriteRelease`/OpLog append are unchanged. The two durability mechanisms
serve different failure modes:

| Failure mode | Recovered by |
|---|---|
| Process crash, HA on | standby replays OpLog (etcd/redis) → promoted |
| Process crash, HA off, new structure enabled | rocksdb → lift into `PersistentObjectRoute` on startup |
| rocksdb write fails | publish to the new structure fails; hot `ObjectRoute` and OpLog are unaffected |

Consistency between rocksdb and OpLog is **not** required for correctness of
either path: they are independent recovery sources for different deployments.
A key present in `PersistentObjectRoute` but absent from a restored
`ObjectRoute` is simply a cold entry the lift can serve.

### 3.4 In-memory cache + eviction

`PersistentObjectRoute`'s stripes hold a **bounded** working set, not the full
rocksdb contents. Eviction policy:

- A soft cap `persistent_cache_capacity_` (count or bytes, configurable). When
  exceeded, evict the least-recently-used slot **from the in-memory stripe map
  only** — the rocksdb entry stays. Eviction drops the `KeySlot` the same way
  `ObjectRoute` drops an empty slot (`SlotHandle::reset`, `object_route.h:231`),
  but never deletes the rocksdb key.
- An LRU order is kept per-stripe (or a small global LRU) using an intrusive
  list on `KeySlot`, analogous to the existing `in_flight_hook_` /
  `eviction_hook_` (`object_route.h:169`). A read or write touches the key's
  LRU hook.
- Eviction must respect outstanding `SlotHandle`s: a slot with live handles is
  not dropped (the existing `state_` refcount already enforces this).

### 3.5 Lift mechanism (rocksdb → memory)

`PersistentObjectRoute::FindSlot(key)` (mirroring `object_route.h:761`) is the
lift point:

```
FindSlot(key):
  1. stripe = StripeOf(key); shared_lock(stripe.lock)
  2. hit = stripe.slots.find(key)            // in-memory cache hit
  3. if hit: return SlotHandle(stripe, *hit)
  4. // miss — page in from rocksdb
  5. value = rocksdb.Get(tenant||key)
  6. if not found: return empty SlotHandle
  7. upgrade to unique_lock(stripe.lock)
  8. re-check (race: another lifter may have filled it)
  9. if still absent: emplace slot, deserialize value into record_
 10. touch LRU; if over capacity, evict a victim (rocksdb entry stays)
 11. return SlotHandle(stripe, slot)
```

Lock discipline mirrors `ObjectRoute` (stripe lock only to find/create/drop a
slot; never wait on a slot lock while holding a stripe lock —
`object_route.h:19`). The rocksdb `Get` (step 5) happens **outside** the stripe
lock so a slow disk read does not stall the stripe; the re-check at step 8
collapses concurrent lifts of the same key.

**Lift into the hot `ObjectRoute`**: a key that turns hot (e.g. a write that
needs to mutate it) is lifted all the way: read from `PersistentObjectRoute`
(or rocksdb), publish into `ObjectRoute`, and **remove from
`PersistentObjectRoute`** (Delete from rocksdb if it should now be hot-owned —
or, to avoid churn, keep it in rocksdb as a stale-but-recoverable copy and
rely on the at-most-one-structure invariant at the in-memory level). The
invariant is enforced at the `Namespace` accessor layer (3.7).

### 3.6 Code sharing: template the route

`ObjectRoute` and `PersistentObjectRoute` are intentionally identical in
shape. To avoid two copies of the stripe/cursor/guard machinery drifting:

- Extract the shared core into a template
  `route::StripedKeyRoute<StoragePolicy>` parameterized by a policy that
  supplies: `OnPublish(slot)` / `OnTeardown(slot)` hooks (rocksdb write vs.
  no-op), `OnFindMiss(key)` (rocksdb lift vs. empty), and `OnEvict(slot)`
  (cache eviction vs. no-op).
- `ObjectRoute = StripedKeyRoute<HotPolicy>` (no persistence, no lift);
  `PersistentObjectRoute = StripedKeyRoute<PersistentPolicy>` (write-through +
  lift + bounded cache).
- The existing `GroupIndex`, `Generation`, `KeySlot`, `SlotHandle`, `Guard`,
  `Cursor` move under the template unchanged. This is a refactor of an
  existing, well-tested header — it should be behavior-preserving for the hot
  path (verified by the existing `object_route_test.cpp`).

If the refactor risk is deemed too high for a first cut, the alternative is to
**copy** `object_route.h` → `object_route_persistent.h` and add the rocksdb
hooks inline, accepting short-term duplication. The template extraction can be
a follow-up. The trade-off is called out in §6.

### 3.7 Unified accessors and traversal (consider both structures)

All reads/writes go through `MetadataAccessorRW`/`MetadataAccessorRO`
(`master_service.h:1854`, `2009`). These are the single chokepoint to make
"consider both structures" real, so the invariant is enforced here:

- `MetadataAccessorRW` resolves the key against `ObjectRoute` first (hot). On
  a hot hit, it behaves exactly as today. On a hot miss, it queries
  `PersistentObjectRoute` (which may lift from rocksdb). The accessor holds
  whichever structure's guard it acquired; it never holds both for the same
  key.
- A write to a key currently cold (only in `PersistentObjectRoute`) first
  lifts it hot (publish into `ObjectRoute`, remove from the persistent cache's
  in-memory map — rocksdb entry deleted or left as stale-recoverable per
  3.5), then mutates under the hot guard. This keeps writes on the hot
  authoritative structure.
- A publish of a brand-new key goes straight to `ObjectRoute` (hot).

**Traversal**: a unified cursor walks both. `Namespace` gains:

```cpp
UnifiedReadCursor()   // concatenates objects.ReadCursor() + persistent.ReadCursor()
UnifiedWriteCursor()  // same, write locks
```

The existing 9 `ReadCursor()` / `WriteCursor()` call sites in
`master_service.cpp` (`1447,2655,2794,3215,4846,7594,10300,11389,11518`) are
changed to the unified cursors. `GetAllKeys` (`3215`),
`VisitNamespaces` (`2282`), `GetGroupMemberKeys` (`1869`), and
`GroupMembers` (`1892`) are updated to read both. Because a key is in at most
one structure, no de-duplication is needed — only that both maps are walked.

`GroupIndex` membership: a grouped key's membership is registered in the
structure that currently holds it. When a key migrates hot↔cold, its group
membership is transferred (RemoveMember on the source's `GroupIndex`,
AddMember on the target's). Each structure keeps its own `GroupIndex` (both
in-memory, as today — `group_index.h` is already per-route). Traversal of
group members unions both indices.

### 3.8 Startup recovery

On master start, if the new structure is enabled and HA/OpLog is **not** the
recovery source (or as a complement), `PersistentObjectRoute` is left empty in
memory and **populated lazily by lift** — we do not bulk-load rocksdb into
memory. The first access to any key lifts it. This keeps startup fast
regardless of metadata volume and is the central payoff of the lift design.

`ObjectCount()` over the union is served from a maintained counter (the sum of
both structures' `object_count_`) plus, for the persistent side, a rocksdb
entry count cached at open (or an approximate `GetApproximateSizes`/IntProperty)
so `Empty()`/quota accounting does not force a full scan.

### 3.9 Configuration

A new config block (mirroring `config/ha_cluster_namespace_config.*`):

```cpp
struct LocalMetadataCacheConfig {
  bool enabled{false};
  std::string rocksdb_path;        // defaults under persistent storage dir
  uint64_t cache_capacity_bytes{...};
  size_t cache_capacity_entries{0}; // 0 => bytes-only
  bool write_through{true};
};
```

Gated behind `STORE_USE_ROCKSDB` at build time and `enabled` at runtime.

## 4. Modification points (checklist)

### 4.1 New files

| File | Purpose |
|---|---|
| `mooncake-store/include/metadata/object_route_persistent.h` | `PersistentObjectRoute` (or the `StripedKeyRoute` template + policies) |
| `mooncake-store/src/metadata/object_route_persistent.cpp` | rocksdb open/close, Put/Delete/Get, lift, LRU eviction |
| `mooncake-store/include/metadata/local_metadata_cache_config.h` + `src/config/local_metadata_cache_config.cpp` | config (follow the `config/*_config.*` pattern) |
| `mooncake-store/tests/object_route_persistent_test.cpp` | unit tests (lift, write-through, eviction, crash-restart) |

### 4.2 Modified files

| File | Change |
|---|---|
| `mooncake-store/CMakeLists.txt` | `STORE_USE_ROCKSDB` option + link + new sources (mirror `STORE_USE_ETCD` at line 38) |
| `dependencies.sh` | install `librocksdb-dev` |
| `mooncake-store/include/metadata/object_route.h` | (if template route) refactor core into template; else unchanged |
| `mooncake-store/include/metadata/namespace.h` | add `PersistentObjectRoute persistent` member; add `UnifiedReadCursor/UnifiedWriteCursor`; transfer group membership on migration |
| `mooncake-store/include/metadata/namespace_table.h` | factory (`master_service.h:1351`) constructs `Namespace` with the persistent route + rocksdb handle |
| `mooncake-store/include/master_service.h` | add `local_metadata_db_` (rocksdb), config field; `MetadataAccessorRW/RO` resolve hot-then-cold and lift |
| `mooncake-store/src/master_service.cpp` | open rocksdb in ctor; update traversal sites (9 ReadCursor + Visit + GroupMembers) to unified; recovery hook |
| `mooncake-store/include/metadata_store.h` | (optional) document that `MetadataPayload` serialization is shared by OpLog and rocksdb |

### 4.3 Explicitly unchanged

- The OpLog path (`OrderedOpLogWriter`, `HaKvBackend`, etcd/redis) — unchanged.
- `StandbyMetadataStore` and the standby apply/restore path — unchanged (the
  new structure is primary-local).
- `ObjectRoute` semantics for the hot path — unchanged except the optional
  template extraction (which is behavior-preserving).
- The Rust store-rs metadata backend — out of scope.

## 5. Risks and trade-offs

- **Refactor risk (§3.6)**: templating `object_route.h` touches a
  load-bearing, well-tested header. Mitigation: keep the hot path
  behavior-preserving and rely on `object_route_test.cpp`; or accept
  short-term duplication for the first cut.
- **Lock order on lift**: a rocksdb `Get` under a stripe lock would stall the
  stripe. Mitigation: lift outside the stripe lock with a re-check
  (§3.5 steps 5–8), exactly as `FindOrCreateSlot` avoids holding the stripe
  lock across slow work.
- **Hot↔cold churn**: a key that flips between hot and cold repeatedly pays
  publish/teardown + rocksdb cost each way. Mitigation: hysteresis — do not
  demote a freshly-touched key immediately; keep a minimum hot residency.
- **rocksdb write failure**: must roll back the in-memory record (§3.3) to
  avoid divergence. The publish returns an error to the caller; the hot
  `ObjectRoute`/OpLog paths are unaffected.
- **Counter accuracy**: `ObjectCount`/quota over the union needs a cached
  persistent-side count (§3.8) to avoid full scans.
- **Group membership transfer**: migration must move `GroupIndex` membership
  atomically with the key's structure change, under the key's lock, to keep
  `GroupMembers` correct.

## 6. Open questions (for review)

1. **Template vs. duplicate**: extract a shared `StripedKeyRoute<Policy>`
   template (cleaner, one copy of the cursor logic) or duplicate
   `object_route.h` into `object_route_persistent.h` (lower refactor risk
   now)? Recommendation: template, with the hot path verified by existing
   tests, because the cursor/guard logic is subtle and duplication will drift.
2. **Hot demotion trigger**: when does a hot key move to the persistent cache?
   Options: (a) never automatically — only explicit overflow past a hot
   capacity; (b) LRU on the hot side too. Recommendation: (a) with a
   configurable hot capacity; the persistent cache is the overflow.
3. **rocksdb entry on hot promotion**: when lifting cold→hot, delete the
   rocksdb entry (strict at-most-one) or leave it stale (cheaper, recoverable)?
   Recommendation: delete, to keep the invariant strict and avoid
   ambiguity on restart.
4. **GroupIndex**: one `GroupIndex` shared by both structures, or one per
   structure with unioned reads? Recommendation: one per structure (matches
   the existing per-route ownership) with unioned `GroupMembers`, since
   migration is rare relative to reads.

## 7. Phasing

1. **Phase 1 — scaffolding**: `STORE_USE_ROCKSDB` CMake, rocksdb open/close,
   `PersistentObjectRoute` with write-through Put/Delete and a trivial
   (unbounded) in-memory cache; no lift yet. Unit tests for Put/Delete/Get.
2. **Phase 2 — lift**: `FindSlot` miss → rocksdb Get → fill; lift-outside-lock
   discipline. Tests for lift + concurrent lift.
3. **Phase 3 — bounded cache + LRU eviction** (memory-only eviction, rocksdb
   stays).
4. **Phase 4 — unified accessors and traversal**: `MetadataAccessorRW/RO`
   hot-then-cold resolution; convert the 9 traversal sites to unified cursors;
   group membership transfer.
5. **Phase 5 — hot↔cold migration policy**: hot capacity + demotion, with
   hysteresis.
6. **Phase 6 — startup recovery + counters**: lazy lift on start, cached
   persistent-side count, integration test (crash → restart → lift).
