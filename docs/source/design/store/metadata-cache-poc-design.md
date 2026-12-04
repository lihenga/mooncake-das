# Metadata Cache PoC Design (single-ObjectRoute, rocksdb-backed, no usage changes)

Status: PoC design — pre-implementation
Scope: `mooncake-store` C++ master metadata layer
Companion: [Metadata Cache rocksdb design](metadata-cache-rocksdb-design.md) (the full two-structure design)
Reference: `3fs/src/storage/chunk_engine` (Rust) — the mem+disk pattern being ported

> **Purpose.** This is a lighter, lower-risk variant of
> `metadata-cache-rocksdb-design.md`, intended to be implemented **first** as a
> proof of concept. The defining difference: it does **not** introduce a second
> metadata structure. The existing `route::ObjectRoute` remains the one and only
> metadata container; a rocksdb backing store is wired *under* it so that the
> code that **uses** metadata — `MetadataAccessorRO/RW` and every traversal
> site — is left untouched. The rocksdb lives behind the same `ObjectRoute` API
> the callers already call.

## 1. What this PoC is and is not

| | This PoC | Full design (`metadata-cache-rocksdb-design.md`) |
|---|---|---|
| Metadata structures | **One** (`ObjectRoute`) | Two (`ObjectRoute` + `MetadataCache`) |
| Usage-side changes | **None** (accessors + 9 traversal sites unchanged) | Unified cursors, accessor hot/cold resolution |
| rocksdb | Backs the one `ObjectRoute` (full data) | Backs the second `MetadataCache` only |
| mem holds | Bounded subset (LRU-evicted to rocksdb) | Hot `ObjectRoute` (unbounded) + bounded `MetadataCache` |
| Data flow | Keys lift into / evict out of the one `ObjectRoute` | Keys migrate between two structures |
| Goal | Prove mem+rocksdb with minimal blast radius | Production two-tier design |

The PoC trades the full design's two-tier separation for **zero usage-side
edits**. The `ObjectRoute` becomes a transparently-backed cache: reads lift
from rocksdb on miss, writes persist to rocksdb on release, eviction pushes
cold entries back to rocksdb. Callers see no difference.

## 2. The single insight that makes "no usage changes" possible

Every metadata access in the master goes through one of two chokepoints, both
of which already live **inside** `ObjectRoute`:

- **Read**: `MetadataAccessorRO::Hold` (`master_service.h:2035`) calls
  `ns->objects.Read(user_key)` → `ObjectRoute::Read` (`object_route.h:401`) →
  `FindSlot(key)` (`object_route.h:761`). **This is the lift point.**
- **Write**: `MetadataAccessorRW` calls `ns->objects.Write/WriteKey` →
  `ObjectRoute::Acquire`/`WriteKey` → `FindOrCreateSlot`; publish/teardown go
  through `PublishLocked` (`object_route.h:804`) / `TearDownLocked`
  (`object_route.h:826`); the write is reported on guard release via
  `RouteObserver::OnWriteRelease` (`namespace.h:122`). **These are the persist
  points.**

So if the rocksdb backing is wired into `FindSlot` (lift), `OnWriteRelease`
(persist on publish/move), and `TearDownLocked` (persist on erase), then:

- `MetadataAccessorRO` / `MetadataAccessorRW` — **unchanged**.
- The 9 `ReadCursor()` traversal sites (`master_service.cpp:1447,2655,2794,
  3215,4846,7594,10300,11389,11518`) — **unchanged** (they iterate the same
  `stripes_`; see §6 for the coverage caveat).
- `GetAllKeys`, `VisitNamespaces`, `GetGroupMemberKeys` — **unchanged**.
- The `NamespaceTable` factory (`master_service.h:1351`) — **unchanged in
  shape** (it gains one constructor argument passed through to `Namespace` →
  `ObjectRoute`; the call site already constructs `Namespace` and is the single
  place a backend handle can be threaded in).

## 3. Architecture

```
MasterService
 └─ namespaces_ (NamespaceTable, master_service.h:1351)
     └─ Namespace (per tenant, namespace.h:37)
          └─ route::ObjectRoute objects   (namespace.h:57)  ← THE ONE structure
               ├─ std::array<Stripe, 1024> stripes_   (object_route.h:518)  [mem, bounded subset]
               ├─ GroupIndex groups_                 (group_index.h)        [mem, rebuilt on lift]
               └─ MetadataBackingStore* backing_      ← NEW: rocksdb, full data (optional, null = legacy)
```

The one new field, `backing_`, is a nullable pointer to a small abstract
interface (`MetadataBackingStore`). When null, `ObjectRoute` behaves exactly as
today (pure in-memory, the shipped default). When set, four things happen
transparently inside the route:

1. **Read miss lifts** from rocksdb (`FindSlot`).
2. **Write release persists** to rocksdb (`OnWriteRelease`).
3. **Teardown deletes** from rocksdb (`TearDownLocked`).
4. **Mem is bounded** by an LRU; overflow evicts the in-memory record back to
   rocksdb (the rocksdb copy is never lost).

`rocksdb` holds the **full** metadata set; `ObjectRoute`'s `stripes_` holds a
**bounded subset** that is currently resident. This is the mem+rocksdb
relationship the requester specified (e+d+e).

## 4. The `MetadataBackingStore` interface

A tiny abstract interface, kept deliberately smaller than the full design's
`MetadataStore`, because the PoC only needs what `ObjectRoute`'s three hook
points call:

```cpp
// include/metadata/backing_store.h
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include "metadata_store.h"   // for MetadataPayload (existing struct_pack type)

namespace mooncake::route {

// A nullable rocksdb-backed store that ObjectRoute uses to lift/persist/erase.
// Null backing => ObjectRoute is pure in-memory (the legacy behavior).
class MetadataBackingStore {
   public:
    virtual ~MetadataBackingStore() = default;

    // Lift one key's serialized payload from rocksdb. nullopt => not present.
    // Called inside FindSlot on a stripe-map miss, BEFORE the exclusive stripe
    // lock is taken for the fill (see §5.1).
    virtual std::optional<std::string> Get(std::string_view tenant,
                                           std::string_view key) const = 0;

    // Persist (insert or overwrite) one key's payload. Called from
    // OnWriteRelease after a publish or a metadata mutation.
    virtual void Put(std::string_view tenant, std::string_view key,
                     std::string_view payload) = 0;

    // Delete one key. Called from TearDownLocked.
    virtual void Erase(std::string_view tenant, std::string_view key) = 0;

    // Iterate ALL keys for a tenant (for GetAllKeys full-coverage and for
    // startup recovery). The callback may stop by returning false.
    using ScanFn = std::function<bool(std::string_view key,
                                      std::string_view payload)>;
    virtual size_t ScanTenant(std::string_view tenant,
                              const ScanFn& fn) const = 0;

    // Per-tenant count (maintained cheaply, e.g. via a merge counter), so
    // ObjectCount/Empty need not lift everything.
    virtual size_t Count(std::string_view tenant) const = 0;
};

}  // namespace mooncake::route
```

One concrete implementation for the PoC: `RocksdbMetadataBackingStore` (§7),
wrapping a single rocksdb `DB*` shared across all tenants (keyed
`tenant||'\0'||key`), exactly as the full design's `MetadataRocksDB`. The
interface is abstract so a `NullMetadataBackingStore` (no-ops, returns
`nullopt`/0) can be used in tests and as the legacy default.

## 5. The four hooks (inside `ObjectRoute`, no caller sees them)

`ObjectRoute` gains one constructor parameter and one member; everything else
is edits to three existing inline methods. The class shape is preserved — same
`Stripe`, `KeySlot`, `Record`, `Guard`, `Cursor`, `kStripeCount`.

### 5.1 Lift on read miss — `FindSlot`

Today (`object_route.h:761`):

```cpp
inline SlotHandle ObjectRoute::FindSlot(std::string_view key) const {
    AssertNotInCursor();
    Stripe& stripe = StripeOf(key);
    std::shared_lock<std::shared_mutex> lock(stripe.lock);
    const auto it = stripe.slots.find(key);
    return it == stripe.slots.end() ? SlotHandle()
                                    : SlotHandle(stripe, it->second);
}
```

PoC: on a stripe-map miss, if `backing_` is set, lift the payload from rocksdb,
deserialize to a `Record`, publish it into a fresh slot, and return that slot.
The lift read happens **outside** the stripe lock (so a slow disk does not stall
the stripe); the fill takes the exclusive stripe lock and rechecks (a racing
lifter may have filled it). `PublishLocked` is called with the deserialized
metadata, so the `Generation`, group membership, and lease wiring are identical
to a normal publish — the lifted object is indistinguishable from one the
master just wrote.

```cpp
inline SlotHandle ObjectRoute::FindSlot(std::string_view key) const {
    AssertNotInCursor();
    Stripe& stripe = StripeOf(key);
    {
        std::shared_lock<std::shared_mutex> rl(stripe.lock);
        const auto it = stripe.slots.find(key);
        if (it != stripe.slots.end()) return SlotHandle(stripe, it->second);
    }
    if (backing_ == nullptr) return SlotHandle();         // legacy: miss = absent

    // Lift from rocksdb outside the stripe lock.
    auto payload = backing_->Get(tenant_id_, key);
    if (!payload.has_value()) return SlotHandle();        // absent on disk too

    std::unique_lock<std::shared_mutex> wl(stripe.lock);
    const auto it = stripe.slots.find(key);
    if (it != stripe.slots.end()) return SlotHandle(stripe, it->second); // racer filled
    // Emplace a slot and publish the lifted record into it. The slot's key_
    // and the in-memory record are now as if the master had just written it.
    auto [slot_it, created] = stripe.slots.try_emplace(std::string(key));
    if (created) slot_it->second.key_ = &slot_it->first;
    KeySlot& slot = slot_it->second;
    // Lifted metadata is publish-into-empty; group membership/lease are wired
    // by PublishLocked exactly as on the write path.
    PublishLiftedLocked(slot, DeserializePayload(*payload));
    AccountResident(slot);                               // §5.4 occupancy
    MaybeEvict();                                        // §5.4 bounded mem
    return SlotHandle(stripe, slot);
}
```

`PublishLiftedLocked` is a thin sibling of `PublishLocked` that builds the
`Record` from a deserialized payload instead of constructor args, assigns a
fresh `Generation`, wires group membership + lease, and bumps `object_count_`.
It does **not** call `backing_->Put` (the data came *from* rocksdb).

**Result**: `MetadataAccessorRO::Hold` and `MetadataAccessorRW`'s `Write`/
`WriteKey` now transparently find lifted entries. No caller changes.

> Note on `tenant_id_`: the PoC adds a `tenant_id` member to `ObjectRoute`
> (set at construction from the `Namespace`'s id), purely so the backing store
> can be keyed per-tenant. This is internal; no caller reads it.

### 5.2 Persist on write release — `OnWriteRelease`

`Namespace::OnWriteRelease` (`namespace.h:122`) already runs on every write
guard release, syncing the in-flight list + eviction index + policy. The PoC
adds the rocksdb persist there. Because `OnWriteRelease` already receives the
`WriteGuard` (which exposes `metadata()` and `key()`), the persist is one line:

```cpp
void Namespace::OnWriteRelease(const route::WriteGuard& guard) override {
    SyncInFlight(guard);
    eviction_index_->OnWrite(guard);
    if (policy_ != nullptr) policy_->OnWriteRelease(Context(guard));
    // NEW: persist the current publication to rocksdb (insert/overwrite).
    if (backing_ != nullptr && guard.has_object()) {
        backing_->Put(id_.value(), guard.key(),
                      SerializePayload(guard.metadata()));
    }
}
```

`SerializePayload` is the existing `MetadataPayload` serialization
(`struct_pack`, as `SerializeMetadataForOpLogFromReplicaDescriptors` at
`master_service.cpp:11978`) — reused, not reinvented. This covers publish,
replica-add/move, soft-pin, and any other mutation: they all release the write
guard, so they all persist. A teardown is distinguished in §5.3.

### 5.3 Erase on teardown — `TearDownLocked`

Today (`object_route.h:826`) `TearDownLocked` clears the in-memory record and
drops group membership. The PoC deletes the rocksdb copy too. Because
`TearDownLocked` runs under the slot lock (before `OnWriteRelease`), and the
guard release that follows sees `has_object()==false`, the §5.2 persist is
correctly skipped for a teardown. So the erase goes here:

```cpp
inline void ObjectRoute::TearDownLocked(KeySlot& slot) {
    const std::string& group_id = slot.record_->metadata.group_id;
    if (!group_id.empty()) (void)groups_.RemoveMember(group_id, slot.key());
    if (backing_ != nullptr)                              // NEW
        backing_->Erase(tenant_id_, slot.key());
    slot.record_.reset();
    slot.state_.fetch_and(~KeySlot::kOccupied, std::memory_order_relaxed);
    object_count_.fetch_sub(1, std::memory_order_relaxed);
    AccountFreed(slot);                                   // §5.4 occupancy
}
```

### 5.4 Bounded mem — LRU eviction back to rocksdb

The `ObjectRoute`'s `stripes_` now holds a **bounded subset** of the rocksdb
full set. Eviction drops an in-memory record **without touching rocksdb**
(rocksdb keeps the full copy). This is the crucial difference from today's
behavior, where dropping a record loses the object — here it only means "next
read lifts it back."

Occupancy accounting and the watermark sweep reuse the full design's mechanism
(§3.5 of `metadata-cache-rocksdb-design.md`), implemented now on the one
`ObjectRoute`:

- Each `KeySlot` with a record charges `bytes()` (serialized payload size +
  fixed overhead).
- `live_bytes_` / `live_entries_` are `std::atomic<size_t>`, bumped in
  `AccountResident`/`AccountFreed`.
- `MaybeEvict()` runs after each lift/publish: if `live_bytes_` exceeds
  `high_watermark_bytes` (or the count equivalent), walk the LRU tail and
  `TearDownLocked`-without-Erase the coldest entries whose `state_` refcount
  is 1 (no outstanding guard). The eviction path calls a **memory-only** teardown
  variant that clears the record but **skips `backing_->Erase`** — rocksdb
  keeps the data. The slot is then dropped from the map (its `object_count_`
  decrement reflects "no longer resident," not "gone").

```cpp
void ObjectRoute::EvictToLowWatermark() {
    while (OverHighWatermark()) {
        KeySlot* victim = lru_.PopColdestEvictable();   // refcount==1, not in a cursor
        if (victim == nullptr) break;                   // everything pinned
        std::unique_lock<std::shared_mutex> wl(StripeOf(victim->key()).lock);
        // Memory-only teardown: clear record, drop group membership, but do
        // NOT call backing_->Erase (rocksdb keeps the full copy).
        TearDownResidentOnlyLocked(*victim);
        AccountFreed(*victim);
    }
}
```

This is the "metadata flows between mem and rocksdb" behavior (d): a key enters
mem on publish or on lift-read, and leaves mem (back to rocksdb) under LRU
pressure; rocksdb always holds the full set.

### 5.5 `object_count_` semantics

With eviction, `object_count_` no longer equals "objects known to the master"
but "objects currently **resident** in mem." The PoC keeps `object_count_` as
the resident count (cheap, already atomic) and adds `backing_->Count(tenant)`
for the full-set count. `ObjectRoute::ObjectCount()` continues to return the
resident count (no caller breakage); a new `ObjectCountTotal()` returns
`backing_->Count(...)` for the few places that need the full count (§6).

## 6. The one usage-side consideration: traversal coverage (e + f)

The requester's point (e+f): "the parts that use metadata must accommodate
mem+rocksdb." In this PoC that consideration has **one** consequence, not a
sweeping one:

- `ReadCursor()` (`object_route.h:656` `Settle`) walks only `stripes_`, i.e.
  the **resident subset**. A key currently evicted to rocksdb is not visited by
  a cursor. For the 9 traversal sites, this is usually fine (they act on what
  is resident: eviction sweeps, expiry, cleanup of in-flight work). But
  **`GetAllKeys`** (`master_service.cpp:3215`) and any "list every key"
  semantics must see the full set, not just the resident subset.

The PoC handles this with a **single, localized** change to `GetAllKeys` —
the only usage-site edit in the whole PoC, and it is additive:

```cpp
// master_service.cpp, GetAllKeys: instead of (or in addition to) the cursor,
// scan the backing store for the full key set when a backing is configured.
auto GetAllKeys(const TenantId& tenant_id) {
    std::vector<std::string> all_keys;
    ...
    if (ns->objects.has_backing()) {
        // Full coverage from rocksdb; payload not needed, only keys.
        ns->objects.backing()->ScanTenant(tenant_id, [&](auto key, auto /*payload*/) {
            all_keys.emplace_back(key);                  // user_key is the payload's
            return true;                                 // field; decode if needed
        });
        return all_keys;
    }
    // Legacy path (no backing): cursor over resident entries, as today.
    for (auto object : ns->objects.ReadCursor()) { ... }
}
```

This is the **only** caller touched. The other 8 cursor sites operate on
resident entries by design (eviction, expiry, drain, in-flight sweeps) and
need no change: a key not resident has no in-flight work and is not an eviction
candidate, so skipping it is correct. The PoC documents this explicitly so a
reviewer can audit each of the 8 sites (§9).

If a future caller needs full-set cursor semantics, it can lift-all via
`ScanTenant` then cursor — but the PoC does not require that.

## 7. rocksdb backing implementation

One concrete class, deliberately minimal:

```cpp
// src/metadata/rocksdb_metadata_backing.{h,cpp}
class RocksdbMetadataBackingStore : public route::MetadataBackingStore {
   public:
    static std::unique_ptr<RocksdbMetadataBackingStore> Open(
        const std::string& path, const MetadataCacheConfig& cfg);

    std::optional<std::string> Get(std::string_view t, std::string_view k) const override;
    void Put(std::string_view t, std::string_view k, std::string_view v) override;
    void Erase(std::string_view t, std::string_view k) override;
    size_t ScanTenant(std::string_view t, const ScanFn& fn) const override;
    size_t Count(std::string_view t) const override;     // merge-operator counter

   private:
    std::unique_ptr<rocksdb::DB> db_;
    rocksdb::WriteOptions wo_async_, wo_sync_;
    // key codec: prefix byte || tenant || '\0' || user_key (one CF, as 3fs)
};
```

- One rocksdb `DB*` per master process (not per tenant), shared by all
  `ObjectRoute`s via the `NamespaceTable` factory.
- Key codec: one-byte prefix families in one column family, mirroring 3fs
  `MetaKey` (`3fs/src/storage/chunk_engine/src/meta/meta_key.rs`). For the PoC,
  two families suffice: `kObjectMeta` (tenant||key → payload) and
  `kObjectCount` (tenant → int64 delta, merge operator).
- `Put`/`Erase` use a `WriteBatch` so the object meta and the count delta stay
  consistent (as 3fs `add_chunk`/`remove` do, `meta_store.rs:143/279`).
- `ScanTenant` is a prefix scan with 4 MiB readahead (3fs `rocksdb.rs:92`).

Build integration: `STORE_USE_ROCKSDB` CMake option (mirror `STORE_USE_ETCD`
at `mooncake-store/CMakeLists.txt:38`); `librocksdb-dev` in `dependencies.sh`.
Gated at runtime by config, default off.

## 8. Startup recovery from rocksdb (c)

Requirement (c): on startup, recover metadata from rocksdb. The PoC does this
**lazily**, not by bulk-loading — the same choice 3fs makes (`Engine::open`
builds an empty `LockMap`, lifts on first `get`; `engine.rs:31`). So for the
PoC, "recovery" is:

1. `MasterService` opens the shared `RocksdbMetadataBackingStore` (if enabled).
2. `namespaces_` factory threads the backing into each `Namespace` →
   `ObjectRoute`. `stripes_` starts **empty**.
3. The first read of any key lifts it from rocksdb (§5.1). The first
   `GetAllKeys` scans rocksdb (§6). `ObjectCountTotal()` returns
   `backing_->Count`.

This means the master is **immediately ready** without scanning rocksdb; each
key pays one lift on first access. For a PoC this is the right default — it
proves the mechanism with no recovery-time cost. A bulk pre-warm
(`ScanTenant` → publish each into `stripes_`) is available as a config option
(`MetadataCacheConfig::warm_start`) for cases that want amortized first-access
latency, but it is optional and off by default.

The PoC's recovery test (§10) verifies: write K keys → restart the master
(without HA/OpLog) → every key is readable via `GetOrLift`, and `GetAllKeys`
returns all K — proving rocksdb is the full durable source.

## 9. Audit of the 9 traversal sites (why only GetAllKeys changes)

| Site | File:line | Acts on | Needs full-set? | PoC change |
|---|---|---|---|---|
| `GetAllKeys` | `master_service.cpp:3215` | all keys | **yes** | scan backing (§6) |
| eviction round | `10300` | resident objects | no | none |
| `RemoveTenantObjects` | `7594` | removable objects | no* | none |
| expiry/cleanup | `2655`, `2794` | in-flight work | no | none |
| regex key search | `4846` | keys | yes** | none (cursor) or backing scan |
| drain (source seg) | `11389`, `11518` | objects on a segment | no | none |
| write cursor (restore) | `1447` | resident | no | none |

\* `RemoveTenantObjects` semantically wants all removable objects; in the PoC
an evicted-to-rocksdb key is not removable (it has no in-flight replicas in
mem). If full-set removal is required, it can call `ScanTenant` and lift each
candidate — but the PoC leaves it cursor-based and documents the limitation.
\*\* regex search: if it must find evicted keys, route through `ScanTenant`.
The PoC documents this rather than changing it, so the behavior is explicit.

The point: **only `GetAllKeys` is edited**, and even there the change is
additive (backing scan when configured, legacy cursor otherwise). The other 8
sites are unchanged and their semantics are documented.

## 10. Config

The PoC reuses the `MetadataCacheConfig` from the full design
(`metadata-cache-rocksdb-design.md` §3.8) — same env vars
(`MC_STORE_METADATA_CACHE_*`), same watermark machinery, same `FromEnvironment`
pattern as `LocalHotCacheConfig`. The PoC adds one field:

```cpp
struct MetadataCacheConfig {
    // ... (bytes/keys high/low watermarks, eviction policy, path, enabled) ...
    bool warm_start = false;   // PoC: bulk-load rocksdb into mem on startup
};
```

A minimal PoC deployment:

```
MC_STORE_METADATA_CACHE_ENABLED=1
MC_STORE_METADATA_CACHE_PATH=/var/lib/mooncake/meta-cache
MC_STORE_METADATA_CACHE_MEMORY_BUDGET_BYTES=1073741824   # 1 GiB resident cap
```

rocksdb holds the full set; mem holds ≤ ~900 MiB (high watermark) driven down
to ~800 MiB (low).

## 11. Files

### New

| File | Contents |
|---|---|
| `mooncake-store/include/metadata/backing_store.h` | `MetadataBackingStore` interface (§4) |
| `mooncake-store/include/metadata/rocksdb_metadata_backing.h` | `RocksdbMetadataBackingStore` (§7) |
| `mooncake-store/src/metadata/rocksdb_metadata_backing.cpp` | impl |
| `mooncake-store/include/metadata/cache/metadata_cache_config.h` | `MetadataCacheConfig` (reuse from full design) |
| `mooncake-store/src/config/metadata_cache_config.cpp` | `FromEnvironment`, `ResolveAndValidate` |
| `mooncake-store/tests/object_route_backing_test.cpp` | lift/persist/evict/restart tests (§12) |

### Modified (minimal)

| File | Change | Lines touched |
|---|---|---|
| `mooncake-store/include/metadata/object_route.h` | add `backing_` + `tenant_id_` + `lru_` + occupancy atomics; edit `FindSlot` (lift), `TearDownLocked` (erase), add `PublishLiftedLocked`, `EvictToLowWatermark`, `ObjectCountTotal`, `has_backing`/`backing` accessors | ~3 methods + ctor |
| `mooncake-store/include/metadata/namespace.h` | `OnWriteRelease` calls `backing_->Put`; ctor threads `backing`+`tenant_id` into `objects` | 2 lines |
| `mooncake-store/include/metadata/namespace_table.h` | `Factory` carries a `MetadataBackingStore*` | ctor signature |
| `mooncake-store/include/master_service.h` | hold `shared_ptr<MetadataBackingStore> metadata_backing_`; pass into `namespaces_` factory | 2 lines |
| `mooncake-store/src/master_service.cpp` | open backing in ctor; **`GetAllKeys`** backing-scan branch | 1 method |
| `mooncake-store/CMakeLists.txt` | `STORE_USE_ROCKSDB` + link + sources | mirror `STORE_USE_ETCD` |
| `dependencies.sh` | `librocksdb-dev` | 1 line |
| `mooncake-common/include/environment_variables.h` | `MetadataCacheEnvironmentVariables` | 1 struct |

### Unchanged (the win)

- `MetadataAccessorRO` / `MetadataAccessorRW` — **untouched**.
- 8 of 9 traversal sites — **untouched**.
- `PublishLocked` (the write path) — **untouched** (persist happens in
  `OnWriteRelease`, not in publish).
- `GroupIndex`, `EvictionIndex`, `NamespacePolicy` — **untouched**.
- OpLog / HA / `StandbyMetadataStore` — **untouched**.
- Rust store-rs — **untouched**.

## 12. PoC tests (prove each requirement)

| Requirement | Test |
|---|---|
| (a) mem+rocksdb | publish a key → crash mem → read lifts from rocksdb; verify payload |
| (b) mem bounded | publish K keys with `memory_budget_bytes` < K·bytes → `live_bytes_` ≤ high; verify some keys evicted from mem but readable via lift |
| (c) startup recovery | write K keys → destroy master → reopen (no OpLog) → every key readable; `GetAllKeys` returns K |
| (d) flow mem↔rocksdb | publish → evict (LRU) → read (lift back) → mutate (persist) → evict → read (sees mutation) |
| (e) rocksdb full, mem subset | after eviction, `ObjectCountTotal()` == K, `ObjectCount()` (resident) < K |
| (f) usage accommodates both | `MetadataAccessorRO/RW` unchanged; `GetAllKeys` returns full set via backing scan |
| no-usage-change guard | compile with backing=null → behavior identical to today (run existing `object_route_test.cpp`, `master_service_test.cpp`) |

## 13. Risks and scope limits (explicit for a PoC)

- **Eviction loses in-flight state**: an evicted key's `ObjectState`
  (replication tasks, processing flags) is not in `MetadataPayload` and is not
  restored on lift. The PoC only evicts keys with **no in-flight work**
  (`state_` refcount==1 and `HasWorkInFlight()==false`), matching how the
  in-flight list already gates eviction. This is the same constraint the
  shipped `EvictionIndex` enforces.
- **`object_count_` semantics change**: it becomes "resident," not "known."
  Callers that today treat it as the total must switch to `ObjectCountTotal()`
  (audited in §9; only `GetAllKeys` and quota accounting likely care).
- **Cursor coverage**: only resident entries (§6, §9). Documented; only
  `GetAllKeys` is routed through the backing for full coverage.
- **One rocksdb, no HA**: this PoC's rocksdb is local-disk only; it is a
  recovery source for the single-node (HA-off) case, parallel to (not
  replacing) OpLog/etcd. It does not make the master HA.
- **Lift latency**: a cold read pays one rocksdb Get. The PoC is acceptable
  for metadata (small values, bloom-filtered); the full design's two-tier
  separation is the production answer if lift latency matters on the hot path.

## 14. Relationship to the full design

This PoC is a **strict subset** of the ideas in
`metadata-cache-rocksdb-design.md`: same rocksdb wrapper, same key codec, same
`MetadataPayload` serialization, same watermark eviction, same lazy-start
recovery. The difference is **where the backing attaches**:

- **PoC**: `MetadataBackingStore` attaches to the existing `ObjectRoute` (one
  structure, no usage changes). Lower risk, smaller blast radius, proves the
  mem+rocksdb mechanism end-to-end.
- **Full design**: a separate `MetadataCache` structure is introduced, with
  unified cursors and hot/cold accessor resolution. Higher risk, production
  shape.

The PoC is intended to be implemented first. If it validates the mechanism, the
full design can either layer the second structure on top, or — if the
single-structure transparent backing proves sufficient in practice — the PoC
may be promoted to the production design and the second structure deferred.
