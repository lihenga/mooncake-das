# Metadata Cache Design (C++ rocksdb-backed, adapted from 3fs chunk_engine)

Status: Design proposal (C/C++ implementation, no Rust)
Scope: `mooncake-store` C++ master metadata layer
Reference: the Rust `chunk_engine` in the **3fs** repository
(`code_base/3fs/src/storage/chunk_engine/`) — the pattern being ported.
All `3fs/src/...` paths below are relative to the 3fs repo root, not this repo.
Related: [Metadata Management](metadata-management.md),
[Persistent Metadata Cache Design](persistent-metadata-cache-design.md)

> This document specifies a C/C++ implementation of a rocksdb-backed
> metadata cache for the mooncake-store master, adapted from the Rust
> `chunk_engine` in `3fs/src/storage/chunk_engine`. The goal is to replicate
> that engine's **mem + disk + load(lift) / unload(offload)** mechanism in C++,
> using rocksdb directly, with no Rust.

## 1. Reference design (3fs chunk_engine) — what we are porting

The 3fs `chunk_engine` is a clean, small example of the pattern the requester
asked for. This section records its mechanism so the C++ port is faithful.

### 1.1 Layering (`3fs/src/storage/chunk_engine/src/`)

```
Engine                                    (core/engine.rs)
 ├─ meta_cache: LockMap<Bytes, Arc<Chunk>>   in-memory cache (lazy load)
 ├─ meta_store: Arc<MetaStore>               rocksdb persistence
 │     └─ RocksDB { db, write_options[2] }   (meta/rocksdb.rs)
 ├─ allocators                              (disk space, out of scope)
 └─ writing_list                            uncommitted-but-in-flight writes
```

- **`MetaStore`** (`meta/meta_store.rs`) is the rocksdb layer. It persists
  **multiple keyed indexes per object** in one rocksdb, written atomically via
  a single `WriteBatch`:
  1. `chunk_meta_key(chunk_id)` → serialized `ChunkMeta` (the object record).
  2. `pos_to_chunk_key(pos)` → `chunk_id` (secondary index, physical→logical).
  3. `group_bits_key(group_id)` ← `MergeState` (rocksdb **Merge operator** for
     the group's 256-bit allocation bitset; `meta/meta_merge.rs`).
  4. `used_size_key(prefix)` ← `i64` delta (Merge operator, running size).
  5. `timestamp_key(ts, chunk_id)` → `chunk_id` (time-ordered index for
     eviction/scan by age).
  6. `writing_chunk_key(chunk_id)` → `ChunkMeta` (WAL for in-flight writes).
- **`RocksDB`** wrapper (`meta/rocksdb.rs:11`) holds `rocksdb::DB` plus two
  pre-built `WriteOptions` (index 0 = async, 1 = `set_sync(true)`), so a caller
  picks sync per write with `write_options[sync as usize]`. Iterator is a
  `DBRawIterator` with a 4 MiB readahead and prefix-scanned `iterate()`.
- **`MetaKey`** (`meta/meta_key.rs`) is a one-byte-prefix key codec: each index
  family gets a prefix byte (`CHUNK_META_KEY_PREFIX=1`, `TIMESTAMP_KEY_PREFIX=6`,
  …), so a single rocksdb holds all families in one column family and they are
  separated by prefix. `chunk_meta_key` bit-nots each id byte so lexical order
  matches the desired scan direction.

### 1.2 The mem + disk + load/unload mechanism (core/engine.rs)

- **Cache**: `meta_cache = LockMap<Bytes, Arc<ChunkArc>>`
  (`engine.rs:22`, capacity `1<<20`, 256 shards). An `Arc<ChunkArc>` is the
  cached entry; the `Arc` **is** the cache-residency/lifetime handle.
- **Load (lift)** — `Engine::get` (`engine.rs:184`):
  ```rust
  let mut entry = self.meta_cache.entry_by_ref(chunk_id);   // shard-locked slot
  match entry.get() {
      Some(chunk) => Ok(Some(chunk.clone())),               // cache hit
      None => {
          let meta = self.meta_store.get_chunk_meta(chunk_id)?;   // rocksdb Get
          if let Some(meta) = meta {
              let chunk = Arc::new(allocator.reference(meta, true));
              entry.insert(chunk.clone());                  // fill cache
              Ok(Some(chunk))
          } else { Ok(None) }
      }
  }
  ```
  The miss path does the rocksdb `Get` **inside the `LockMap` entry guard**,
  then `entry.insert`. This is the "lift": disk → memory, on demand, under the
  per-key shard lock. Concurrent lifters of the same key serialize on the shard.
- **Unload (offload)** — there is **no explicit eviction sweep**. A cached
  entry leaves memory when its last `Arc<ChunkArc>` reference is dropped: the
  `LockMap` entry holds one `Arc`, callers hold `Arc`s for the duration of a
  read/write, and when all are released the entry is removable. The rocksdb
  record remains the durable source of truth, so dropping the in-memory copy
  loses nothing — the next `get` re-lifts it. This is **reference-count-driven
  offload**.
- **Write** — `commit_chunk` (`engine.rs:481`): under the cache entry guard,
  build the new chunk, then **persist first** (`meta_store.move_chunk` /
  `add_chunk` / `remove`, a `WriteBatch`), and only then `entry.insert` the new
  `Arc`. Removal does `meta_store.remove` then `entry.remove()`. The order
  (persist-then-cache) means a crash never leaves memory ahead of disk.
- **Batch** — `commit_chunks` (`engine.rs:520`) locks all entries, accumulates
  one `WriteBatch` across all keys, `meta_store.write(batch, sync)` once, then
  updates the cache entries. Atomic across keys via the single batch.
- **Restart** — `Engine::open` (`engine.rs:31`) opens rocksdb, creates an
  **empty** `LockMap`, and recovers in-flight (`writing_chunk_*`) entries only.
  Cached object metadata is **not** preloaded; it is lifted on first `get`.
  `test_engine_load` proves this: after `drop(engine)` + `Engine::open`, every
  surviving chunk is re-fetched from rocksdb and its data matches.

### 1.3 Why it is a good model for metadata cache

- One rocksdb, multi-index, WriteBatch-atomic writes — maps directly onto
  object metadata (key→ObjectMetadata) plus the indexes mooncake already keeps
  in memory (group membership, eviction order, tenant key-list).
- Load/unload is **implicit and lock-local**: no background eviction thread, no
  global LRU, no quota plumbing. The cache is bounded by outstanding
  references, which for metadata means "keys currently being served." 3fs sizes
  its `LockMap` once at construction (`with_capacity(1<<20)`). A mooncake
  metadata cache runs for weeks with **variable-size records** and long-lived
  accessor handles, so this design adds a **configurable memory-occupancy
  budget** on top (high/low watermarks on bytes + entry count, §3.5 and §3.8) —
  the same convention the rest of mooncake already uses
  (`OffsetAllocatorBackendConfig`, `ShardAllocator`). The core lift/unload
  discipline is identical to 3fs; only the *bounding* is made explicit and
  tunable.
- C++ has every primitive this needs: `rocksdb::DB`, `WriteBatch`, merge
  operators, `std::shared_ptr` for the `Arc` role, and a striped
  `std::shared_mutex` map that is already the mooncake `ObjectRoute`.

## 2. Target: mooncake metadata cache in C++

### 2.1 What persists

The primary's authoritative in-memory structure is `route::ObjectRoute`
(`mooncake-store/include/metadata/object_route.h`): a 1024-stripe sharded
`unordered_map<string, KeySlot>` holding `ObjectMetadata` + `ObjectState`, one
per tenant (`metadata::Namespace::objects`, `namespace.h:57`). Today it is
**in-memory only**; durability is via OpLog→etcd/redis (HA path). rocksdb is
absent from the whole repo.

We add a rocksdb-backed **metadata cache** that mirrors the 3fs pattern:

- **rocksdb is the durable backing store** for a metadata record's *envelope*
  (the serializable subset already defined as `MetadataPayload` in
  `mooncake-store/include/metadata_store.h`, which `SerializeMetadataForOpLog`
  produces via `struct_pack` at `master_service.cpp:11978`).
- An **in-memory cache** (`MetadataCache`) holds hot `ObjectMetadata` records,
  keyed by `(tenant_id, user_key)`, striped like `ObjectRoute`.
- **Lift** = rocksdb Get → fill cache on a miss; **unload** = drop the cached
  record when its last shared handle is released (and/or via LRU eviction).

The cache coexists with the existing `ObjectRoute`. The relationship (same key
space, two-level; or cold tier only) was settled in
`persistent-metadata-cache-design.md` as **same key space**: a key is in the
hot `ObjectRoute` or in the `MetadataCache`, not both. This document focuses on
the C++ mechanics of the cache itself, which are independent of that routing
policy.

### 2.2 Component map (C++ ↔ 3fs Rust)

| 3fs (Rust) | C++ port (mooncake) | Location |
|---|---|---|
| `RocksDB { db, write_options[2] }` | `class MetadataRocksDB` | new `include/metadata/cache/rocksdb_store.h` |
| `MetaKey` (prefix codec) | `struct MetadataKeyCodec` | new `include/metadata/cache/key_codec.h` |
| `MetaStore` (multi-index + WriteBatch) | `class MetadataStore` (rocksdb layer) | new `include/metadata/cache/metadata_store.h` |
| `MetaMergeOp` | `MetadataMergeOperator` (rocksdb `MergeOperator`) | same file |
| `LockMap<Bytes, Arc<Chunk>>` | `class MetadataCache` (striped `shared_mutex` + `shared_ptr`) | new `include/metadata/cache/metadata_cache.h` |
| `ChunkArc` (Arc) | `std::shared_ptr<MetadataEntry>` | same |
| `Engine::get` (lift) | `MetadataCache::GetOrLift` | same |
| `Engine::commit_chunk` | `MetadataCache::Publish/Erase` (persist-then-cache) | same |
| `Engine::open` (restart) | `MetadataCache::Open` (empty cache, lazy lift) | same |

## 3. C++ design

### 3.1 rocksdb wrapper — `MetadataRocksDB`

Mirrors `meta/rocksdb.rs:11`. Header-only C++ over `<rocksdb/db.h>`:

```cpp
// include/metadata/cache/rocksdb_store.h
#pragma once
#include <memory>
#include <string>
#include <string_view>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/write_batch.h>
#include <rocksdb/merge_operator.h>

namespace mooncake::metadata::cache {

struct RocksDBConfig {
    std::string path;
    bool create = true;
    bool read_only = false;
};

class MetadataRocksDB {
   public:
    // Opens the DB, installs the merge operator (§3.3), enables bloom filter
    // on the block-based table (3fs sets bloom 10.0, false).
    static std::shared_ptr<MetadataRocksDB> Open(const RocksDBConfig& cfg);

    // Pinnable get — zero-copy slice, like get_pinned in rocksdb.rs:56.
    bool Get(std::string_view key, std::string* value) const;
    bool Put(std::string_view key, std::string_view value, bool sync);
    bool Delete(std::string_view key, bool sync);
    // One WriteBatch, atomic — mirrors MetaStore::write (meta_store.rs:139).
    bool Write(rocksdb::WriteBatch& batch, bool sync);

    // Prefix scan with 4 MiB readahead (rocksdb.rs:92). The callback may stop
    // iteration by returning false.
    using ScanFn = std::function<bool(std::string_view key, std::string_view value)>;
    size_t ScanPrefix(std::string_view prefix, const ScanFn& fn) const;

    rocksdb::DB* db() const { return db_.get(); }

   private:
    explicit MetadataRocksDB(std::unique_ptr<rocksdb::DB> db,
                             rocksdb::WriteOptions async_wo,
                             rocksdb::WriteOptions sync_wo)
        : db_(std::move(db)), wo_{async_wo, sync_wo} {}
    std::unique_ptr<rocksdb::DB> db_;
    rocksdb::WriteOptions wo_[2];  // [0]=async, [1]=sync, indexed by `sync`
};

}  // namespace mooncake::metadata::cache
```

- `Open` sets `create_if_missing`, installs a `BlockBasedTableOptions` bloom
  filter, and registers the merge operator (§3.3) — exactly the options in
  `rocksdb.rs:27-44`.
- `wo_[sync]` mirrors the Rust `[write_options[sync as usize]]` trick.
- Build integration: add `STORE_USE_ROCKSDB` in `mooncake-store/CMakeLists.txt`
  (mirroring the `STORE_USE_ETCD` block at line 38), link `rocksdb` (system
  `librocksdb` via `find_package`, or FetchContent), and gate the new sources.

### 3.2 Key codec — `MetadataKeyCodec`

Mirrors `MetaKey` (`meta/meta_key.rs`): one-byte-prefix families in one column
family. For metadata cache we need fewer families than 3fs:

```cpp
// include/metadata/cache/key_codec.h
struct MetadataKeyCodec {
    static constexpr uint8_t kObjectMeta   = 1;  // (tenant,key) -> MetadataPayload
    static constexpr uint8_t kGroupMember  = 2;  // group_id -> member key (merge)
    static constexpr uint8_t kTenantIndex  = 3;  // tenant_id -> key (scan list)
    static constexpr uint8_t kTimestamp    = 4;  // (ts, key) -> key (age scan)
    static constexpr uint8_t kWriting      = 5;  // in-flight publish WAL
    static constexpr uint8_t kObjectCount  = 6;  // tenant -> count (merge)

    // kObjectMeta:  prefix || tenant_id || '\0' || user_key
    static std::string ObjectMetaKey(std::string_view tenant, std::string_view key);
    static std::string ObjectMetaPrefix(std::string_view tenant);

    // kTimestamp:   prefix || be64(ts) || key   (big-endian => ordered scan)
    static std::string TimestampKey(uint64_t ts, std::string_view key);
    static std::string TimestampPrefix();

    // kGroupMember (merge): prefix || group_id
    static std::string GroupMemberKey(std::string_view group_id);

    // kObjectCount (merge): prefix || tenant_id
    static std::string ObjectCountKey(std::string_view tenant);
};
```

The byte-prefix scheme lets one rocksdb hold all index families and scan any
one by prefix, as 3fs does. `kTimestamp` gives the age-ordered scan that 3fs
uses for eviction candidate selection (`query_chunks_by_timestamp`,
`meta_store.rs:99`).

### 3.3 Merge operator — group membership + object count

3fs uses rocksdb Merge for `group_bits` (allocation bitset) and `used_size`
(signed delta). For metadata cache, two values benefit from Merge:

- **`kGroupMember`**: a group's member-set is append/remove over time. A merge
  operand encodes `+member_key` or `-member_key`; the full merge folds operands
  into the stored set. This lets group membership updates be batched and
  conflict-free, exactly as 3fs folds `MergeState::acquire/release` into
  `GroupState` (`meta_merge.rs`).
- **`kObjectCount`**: per-tenant count as an `int64_t` delta, mirroring 3fs
  `used_size` (`meta_merge.rs` USED_SIZE branch). Avoids recounting on restart.

```cpp
// A rocksdb MergeOperator subclass.
class MetadataMergeOperator : public rocksdb::MergeOperator {
   public:
    explicit MetadataMergeOperator() : rocksdb::MergeOperator("metadata_merge") {}
    bool FullMergeV2(const MergeOperationInput& in,
                     MergeOperationResult* out) const override;
    bool PartialMergeMulti(const rocksdb::Slice& key,
                           const std::deque<rocksdb::Slice>& operand_list,
                           std::string* new_value,
                           Logger* logger) const override;
};
```

`FullMergeV2` dispatches on `key[0]` (the prefix byte), like `MetaMergeOp`
dispatches on `key[0]` in `meta_merge.rs:13`. For `kGroupMember` it applies
add/remove ops to a serialized set; for `kObjectCount` it sums `int64_t` deltas
(byte-for-byte the same logic as 3fs `USED_SIZE_KEY_PREFIX`).

### 3.4 The cache — `MetadataCache`

This is the C++ `LockMap` analogue. mooncake already has the perfect stripe
machinery in `ObjectRoute` (`object_route.h:189` `Stripe{shared_mutex, SlotMap}`),
so the cache reuses the same shape:

```cpp
// include/metadata/cache/metadata_cache.h
class MetadataEntry;  // holds ObjectMetadata (+ObjectState), like ChunkArc holds Chunk

class MetadataCache {
   public:
    static constexpr size_t kStripeCount = 1024;  // match ObjectRoute

    // Capacity is driven entirely by MetadataCacheConfig (§3.8): a byte budget
    // and an entry-count budget, each with high/low watermarks. The cache does
    // NOT take a raw capacity_entries here; it resolves watermarks from config.
    MetadataCache(std::shared_ptr<MetadataRocksDB> db,
                  std::shared_ptr<MetadataStore> store,
                  const MetadataCacheConfig& config);

    // Lift-on-miss, the port of Engine::get (engine.rs:184).
    // Returns a shared handle; the entry stays cached while any handle lives
    // or until eviction drives memory back under the low watermark (rocksdb
    // record always remains).
    std::shared_ptr<MetadataEntry> GetOrLift(std::string_view tenant,
                                             std::string_view key);

    // Persist-then-cache, the port of Engine::commit_chunk (engine.rs:481).
    // Builds a WriteBatch (object meta + indexes), writes rocksdb, then inserts.
    void Publish(std::string_view tenant, std::string_view key,
                 const MetadataPayload& payload, bool sync);

    // Persist-delete-then-drop-cache, port of the remove branch (engine.rs:486).
    void Erase(std::string_view tenant, std::string_view key, bool sync);

    // Atomic multi-key publish, port of commit_chunks (engine.rs:520).
    void PublishBatch(const std::vector<PublishItem>& items, bool sync);

    // Memory-occupancy accounting (§3.5).
    struct Occupancy {
        size_t entries{0};
        size_t bytes{0};
    };
    Occupancy GetOccupancy() const;            // cached atomics; no scan
    const MetadataCacheConfig& config() const { return config_; }

   private:
    struct Stripe {
        mutable std::shared_mutex lock;
        std::unordered_map<std::string, std::shared_ptr<MetadataEntry>> slots;
    };
    std::array<Stripe, kStripeCount> stripes_;

    // LRU for bounded residency (3fs relies on Arc refcount alone; we add an
    // explicit LRU because metadata handles can be long-lived). The LRU also
    // tracks per-entry bytes so eviction can drive a BYTE budget, not just a
    // count — see §3.5.
    LruTracker lru_;

    // Live occupancy counters, updated on every insert/evict. std::atomic so
    // GetOccupancy() and the eviction trigger (MaybeEvict) read them lock-free.
    std::atomic<size_t> live_entries_{0};
    std::atomic<size_t> live_bytes_{0};

    const MetadataCacheConfig config_;
    std::shared_ptr<MetadataRocksDB> db_;
    std::shared_ptr<MetadataStore> store_;

    // The eviction driver. Called after every insert that bumps occupancy;
    // also callable from a periodic maintenance tick for pinned-entry retry.
    void MaybeEvict();
    // Charge/credit the live occupancy counters (and LRU) on insert/drop.
    void AccountInsert(const std::shared_ptr<MetadataEntry>& e);
    void AccountErase(const std::shared_ptr<MetadataEntry>& e);
};
```

#### GetOrLift — the lift mechanism (C++)

Direct port of `Engine::get` (`engine.rs:184-209`):

```cpp
std::shared_ptr<MetadataEntry> MetadataCache::GetOrLift(
    std::string_view tenant, std::string_view key) {
    const auto mkey = MetadataKeyCodec::ObjectMetaKey(tenant, key);
    Stripe& s = StripeOf(key);
    // 1. cache hit under shared lock (fast path)
    {
        std::shared_lock<std::shared_mutex> rl(s.lock);
        auto it = s.slots.find(std::string(key));
        if (it != s.slots.end()) {
            lru_.Touch(it->second);          // refresh LRU
            return it->second;
        }
    }
    // 2. miss: lift from rocksdb under exclusive stripe lock
    std::unique_lock<std::shared_mutex> wl(s.lock);
    auto it = s.slots.find(std::string(key));
    if (it != s.slots.end()) {               // race: another lifter filled it
        lru_.Touch(it->second);
        return it->second;
    }
    std::string value;
    if (!db_->Get(mkey, &value)) {
        return nullptr;                      // not on disk either
    }
    auto entry = std::make_shared<MetadataEntry>(DeserializePayload(value));
    s.slots.emplace(std::string(key), entry);
    AccountInsert(entry);                  // live_entries_++, live_bytes_ += entry->bytes()
    lru_.Add(entry);
    MaybeEvict();                          // drive back under low watermark (§3.5)
    return entry;
}
```

The rocksdb `Get` is done **outside** the shared lock (step 1 misses, releases,
then step 2 takes exclusive). To avoid two `Get`s under contention, a common
refinement (still faithful to 3fs, which does the Get *inside* its `entry`
guard because `LockMap`'s entry guard is per-key, not per-shard) is to take the
exclusive lock first only on miss. The shape — *hit fast path shared, miss
exclusive + recheck + fill* — is identical to `Engine::get`.

#### Publish / Erase — persist-then-cache (C++)

Port of `Engine::commit_chunk` (`engine.rs:481-518`):

```cpp
void MetadataCache::Publish(std::string_view tenant, std::string_view key,
                            const MetadataPayload& payload, bool sync) {
    rocksdb::WriteBatch batch;
    // 1. object meta
    batch.Put(MetadataKeyCodec::ObjectMetaKey(tenant, key),
              struct_pack::serialize(payload));
    // 2. tenant index (for list-all-keys scans)
    batch.Put(MetadataKeyCodec::TenantIndexKey(tenant, key), key);
    // 3. timestamp (for age-based eviction scans)
    batch.Put(MetadataKeyCodec::TimestampKey(payload.timestamp, key), key);
    // 4. group membership (merge) and count (merge)
    if (!payload.group_id.empty())
        batch.Merge(MetadataKeyCodec::GroupMemberKey(payload.group_id),
                    EncodeMemberOp(/*add*/ key));
    batch.Merge(MetadataKeyCodec::ObjectCountKey(tenant),
                EncodeInt64Delta(+1));
    // 5. remove in-flight WAL entry (like remove_writing_chunk_mut)
    batch.Delete(MetadataKeyCodec::WritingKey(tenant, key));
    // persist first — crash never leaves memory ahead of disk
    if (!db_->Write(batch, sync)) throw MetadataCacheError("rocksdb write failed");
    // then cache
    auto entry = std::make_shared<MetadataEntry>(payload);
    Stripe& s = StripeOf(key);
    std::unique_lock<std::shared_mutex> wl(s.lock);
    s.slots[std::string(key)] = entry;
    AccountInsert(entry);                  // live_entries_++, live_bytes_ += entry->bytes()
    lru_.Add(entry);
    MaybeEvict();                          // drive back under low watermark (§3.5)
}
```

`Erase` is the mirror: `batch.Delete(ObjectMetaKey)`,
`batch.Delete(TenantIndexKey)`, `batch.Delete(TimestampKey)`,
`batch.Merge(GroupMemberKey, -member)`, `batch.Merge(ObjectCountKey, -1)`,
`db_->Write(batch, sync)`, then under the stripe lock drop the cache slot and
call `AccountErase(entry)` (decrement `live_entries_`/`live_bytes_`, remove from
LRU). This is exactly `MetaStore::remove` (`meta_store.rs:279`) + `entry.remove()`
(`engine.rs:495`); no `MaybeEvict` is needed on erase since occupancy only drops.

### 3.5 Unload (offload) — bounded, configurable memory occupancy

3fs offloads implicitly via `Arc` refcount drop and bounds its `LockMap` by a
fixed `with_capacity(1<<20)`. For a metadata cache that must keep rocksdb data
occupancy **controllable and configurable**, that is not enough: metadata
records vary in size (replica lists, group ids), and a master may run for weeks.
So the C++ cache makes memory occupancy a **first-class, configurable budget**
with high/low watermarks on both bytes and entry count — exactly the convention
the rest of mooncake already uses (`OffsetAllocatorBackendConfig`,
`include/config/offset_allocator_backend_config.h:25-35`; `ShardAllocator`
high/low drive in `src/storage/distributed/shard_allocator.cpp:660-704`).

#### Occupancy accounting

Every `MetadataEntry` carries its own byte cost, computed once at construction:

```cpp
class MetadataEntry {
   public:
    // The in-memory cost this entry charges against the byte budget: the
    // serialized MetadataPayload size (what rocksdb stores) plus the fixed
    // per-entry overhead (KeySlot-shaped record, replica vector, etc.).
    // Computed once; cheap to read.
    size_t bytes() const noexcept { return bytes_; }
    const std::string& key() const noexcept { return key_; }
    // ... ObjectMetadata/ObjectState accessors ...
   private:
    std::string key_;
    size_t bytes_;
    // ObjectMetadata, ObjectState, ...
};
```

The cache keeps two `std::atomic<size_t>` totals — `live_entries_` and
`live_bytes_` — bumped on every insert, decremented on every drop/evict.
`GetOccupancy()` reads them lock-free; `MaybeEvict()` reads them to decide
whether to sweep. This mirrors how `ShardAllocator::EffectiveUsage` feeds the
watermark check without a scan.

#### Two unload triggers

1. **Reference-count unload (3fs style, implicit)**: `MetadataEntry` is held by
   `shared_ptr`. The cache holds one reference; callers hold one per in-flight
   access. When a caller's last handle drops, the entry is *eviction-eligible*
   (refcount == 1). We do not eagerly remove on drop — that would race the
   stripe lock — but the watermark sweep below reclaims eligible entries first.
   rocksdb is never touched on unload; the record stays durable and a later
   `GetOrLift` re-lifts it. This is the crucial property shared with 3fs:
   **unload loses no data.**

2. **Watermark eviction (explicit, configurable budget)**: after every insert
   that raises `live_bytes_`/`live_entries_`, `MaybeEvict()` checks the high
   watermarks and, if crossed, drives occupancy down to the **low** watermark
   by evicting LRU-tail entries. This is the `ShardAllocator` discipline
   (`shard_allocator.cpp:660-704`): cross high → sweep; stop at low; hysteresis
   via `eviction_active_` so the sweep does not fire on every insert once
   quiescent.

```cpp
void MetadataCache::MaybeEvict() {
    // Cheap lock-free read of the atomic totals.
    const size_t bytes = live_bytes_.load(std::memory_order_relaxed);
    const size_t entries = live_entries_.load(std::memory_order_relaxed);

    const bool over_bytes   = config_.high_watermark_bytes != 0 &&
                              bytes > config_.high_watermark_bytes;
    const bool over_entries = config_.high_watermark_keys != 0 &&
                              entries > config_.high_watermark_keys;
    if (!over_bytes && !over_entries) return;        // below high; nothing to do

    size_t evicted = 0;
    while (evicted < config_.max_evict_per_sweep) {
        // Target the LOW watermark of whichever budget was crossed, like
        // ShardAllocator's projected_usage < eviction_low_watermark_ break.
        const size_t cur_bytes   = live_bytes_.load(std::memory_order_relaxed);
        const size_t cur_entries = live_entries_.load(std::memory_order_relaxed);
        const bool bytes_done   = config_.low_watermark_bytes == 0 ||
                                  cur_bytes <= config_.low_watermark_bytes;
        const bool entries_done = config_.low_watermark_keys == 0 ||
                                  cur_entries <= config_.low_watermark_keys;
        if (bytes_done && entries_done) break;       // drove down to low

        auto victim = lru_.PopColdestEvictable();    // refcount==1 only (not pinned)
        if (!victim) break;                          // everything pinned; stop
        Stripe& s = StripeOf(victim->key());
        std::unique_lock<std::shared_mutex> wl(s.lock);
        if (s.slots.erase(std::string(victim->key()))) {
            live_bytes_.fetch_sub(victim->bytes(), std::memory_order_relaxed);
            live_entries_.fetch_sub(1, std::memory_order_relaxed);
        }
        ++evicted;
    }
    // If we stopped because everything was pinned, a periodic maintenance tick
    // (MaintenanceTick, §3.8) retries once caller handles have released.
}
```

Key properties, all matching mooncake's existing eviction conventions:

- **High triggers, low is the target**: occupancy above `high_watermark_bytes`
  (or `high_watermark_keys`) starts the sweep; it stops when both totals are at
  or below their `low_watermark_*`. Identical to
  `OffsetAllocatorBackendConfig` high/low (`offset_allocator_backend_config.h:23-35`).
- **Pinned entries are skipped**: `PopColdestEvictable` only returns entries
  whose `shared_ptr` refcount is 1 (only the cache holds them). An entry with
  outstanding caller handles stays, like 3fs's "chunk remains readable as long
  as memory holds its reference." If all candidates are pinned, the sweep stops
  early and a maintenance tick retries.
- **Bounded sweep**: `max_evict_per_sweep` (default 4096, matching
  `OffsetAllocatorBackendConfig::max_evict_per_offload`) caps the work done on
  any single insert path so a burst of publishes does not stall the writer.
- **rocksdb never deleted on eviction**: eviction erases the in-memory stripe
  slot only; the rocksdb record persists and is re-lifted on next access.
- **Both budgets independently configurable**: bytes and entry count each have
  their own high/low pair; either crossing triggers the sweep. A deployment can
  bound by bytes alone (set key watermarks to 0), by count alone, or both.

### 3.6 Restart — lazy lift

Port of `Engine::open` (`engine.rs:31-75`): on `MasterService` start, open
rocksdb, construct an **empty** `MetadataCache`, and recover only in-flight
`kWriting` entries (scan the `kWriting` prefix, replay/abort as 3fs's
`occupy_uncommitted_positions` does). All other metadata is lifted on first
access. `ObjectCount`/tenant listing are served from the merge-operator-maintained
counters, so quota/listing need no full scan — mirroring 3fs `used_size`.

### 3.7 Where it plugs into mooncake

- `MasterService` gains `std::shared_ptr<MetadataCache> metadata_cache_`,
  opened in the constructor alongside the existing `namespaces_` factory
  (`master_service.h:1351`). Gated by `STORE_USE_ROCKSDB` + a runtime config
  flag, defaulting off.
- The 9 traversal sites that today walk `ns.objects.ReadCursor()`
  (`master_service.cpp:1447,2655,2794,3215,4846,7594,10300,11389,11518`) gain a
  fallback: on a hot `ObjectRoute` miss, `GetOrLift` the key from the cache
  (which may lift from rocksdb). `GetAllKeys` (`3215`) additionally uses the
  `kTenantIndex` prefix scan so a cold tenant can list keys without lifting
  every value — the analogue of 3fs `query_chunks` (`meta_store.rs:49`).
- Publish/erase paths that already append to the OpLog
  (`master_service.cpp:5703,5812,...`) additionally call
  `metadata_cache_->Publish/Erase` when the cache is enabled. The two
  persistences (rocksdb local, OpLog HA) are independent recovery sources, as
  settled in `persistent-metadata-cache-design.md`.
- `MasterService`'s maintenance loop calls `metadata_cache_->MaintenanceTick()`
  (§3.9) to retry eviction of entries that were pinned during an earlier sweep
  and have since been released, and to expose occupancy metrics.

### 3.8 Configurable memory occupancy — `MetadataCacheConfig`

Memory occupancy is **the** control surface this cache adds over 3fs. It is
exposed through a config struct that follows mooncake's existing config
conventions exactly: a plain struct with `FromEnvironment()`, validated, with
high/low watermarks on both bytes and entry count — the same shape as
`OffsetAllocatorBackendConfig` (`offset_allocator_backend_config.h:20-47`) and
the disk-eviction watermark env vars (`MOONCAKE_DISK_EVICTION_HIGH/LOW_WATERMARK_RATIO`
in `environment_variables.h:37-44`).

```cpp
// include/metadata/cache/metadata_cache_config.h
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace mooncake::metadata::cache {

enum class MetadataEvictionPolicy {
    kNone,   // no eviction; cache grows unbounded (use only for testing)
    kFifo,   // evict oldest by insertion order (cheap, like OffsetEvictionPolicy::FIFO)
    kLru,    // evict least-recently-used (default)
};

struct MetadataCacheConfig {
    // --- enable / location ---
    bool enabled = false;
    std::string rocksdb_path;        // defaults under the persistent storage dir
    bool rocksdb_read_only = false;
    bool write_through = true;       // §3.3 persist-then-cache

    // --- MEMORY OCCUPANCY BUDGET (the focus of this section) ---
    //
    // Two independent budgets: BYTES and ENTRY COUNT. Each has a high/low
    // watermark pair. Crossing EITHER high watermark triggers eviction, which
    // drives BOTH totals down to their respective LOW watermark. A budget is
    // disabled by leaving its high watermark at 0 (then it never triggers).
    //
    // Byte watermarks: the sum of every cached entry's bytes() (serialized
    // payload + per-entry overhead). 0 disables the byte budget.
    size_t high_watermark_bytes = 0;
    size_t low_watermark_bytes  = 0;   // must be < high_watermark_bytes; auto-derived if 0
    double high_ratio_bytes = 0.90;     // when high_watermark_bytes==0 and a budget is set,
    double low_ratio_bytes  = 0.80;     // resolve from a memory_budget_bytes base * ratio

    // An explicit total memory budget (bytes). When set, high/low watermarks
    // default to high_ratio_bytes/low_ratio_bytes of it unless overridden.
    // This is the single knob a deployment sets to cap cache memory.
    size_t memory_budget_bytes = 0;

    // Entry-count watermarks: symmetric with bytes. 0 disables the count budget.
    size_t high_watermark_keys = 0;
    size_t low_watermark_keys  = 0;
    double high_ratio_keys = 0.95;
    double low_ratio_keys  = 0.90;

    // --- eviction behavior ---
    MetadataEvictionPolicy eviction_policy = MetadataEvictionPolicy::kLru;
    // Cap on work done on a single insert-triggered sweep (matches
    // OffsetAllocatorBackendConfig::max_evict_per_offload).
    size_t max_evict_per_sweep = 4096;
    // Maintenance-tick interval for retrying pinned-entry eviction.
    std::chrono::milliseconds maintenance_interval{1000};

    // Resolves high/low watermarks from ratios when explicit bytes are 0, and
    // validates (low < high, ratios in (0,1]). Throws on invalid config.
    void ResolveAndValidate();

    static MetadataCacheConfig FromEnvironment();
};

}  // namespace mooncake::metadata::cache
```

#### Environment variables

Registered in `mooncake-common/include/environment_variables.h` alongside the
existing `LocalHotCacheEnvironmentVariables` / disk-eviction vars, following the
`MC_DEFINE_ENV_VAR` macro pattern:

```cpp
struct MetadataCacheEnvironmentVariables {
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_ENABLED);
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_PATH);
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_MEMORY_BUDGET_BYTES);
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_HIGH_WATERMARK_BYTES);
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_LOW_WATERMARK_BYTES);
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_HIGH_WATERMARK_KEYS);
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_LOW_WATERMARK_KEYS);
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_EVICTION_POLICY);  // none|fifo|lru
    MC_DEFINE_ENV_VAR(std::string, MC_STORE_METADATA_CACHE_MAX_EVICT_PER_SWEEP);
};
```

`FromEnvironment()` parses them with the same `ParseLegacyPositiveSizeOr` /
`Environ::Read` helpers used by `LocalHotCacheConfig::FromEnvironment`
(`src/config/local_hot_cache_config.cpp`), defaulting the cache **disabled**
when `MC_STORE_METADATA_CACHE_ENABLED` is unset/empty.

#### Resolution and defaults

`ResolveAndValidate()` makes the common case a single knob:

1. If `memory_budget_bytes` is set (the recommended single knob) and
   `high_watermark_bytes` is 0, set `high_watermark_bytes =
   memory_budget_bytes * high_ratio_bytes` and `low_watermark_bytes =
   memory_budget_bytes * low_ratio_bytes`.
2. The same derivation for keys is NOT applied from `memory_budget_bytes` (keys
   have no natural budget from bytes); count watermarks stay as configured or 0.
3. Assert `low_watermark_bytes < high_watermark_bytes` and
   `low_watermark_keys < high_watermark_keys` for any enabled budget; ratios in
   `(0, 1]`.
4. If both budgets are 0 and `enabled` is true, the cache runs with
   `eviction_policy = kNone` (unbounded) and logs a warning — useful for tests,
   dangerous in production.

So a deployment sets one variable to cap cache memory, e.g. to 2 GiB:

```
MC_STORE_METADATA_CACHE_ENABLED=1
MC_STORE_METADATA_CACHE_MEMORY_BUDGET_BYTES=2147483648
```

and gets high = 1.8 GiB, low = 1.6 GiB eviction hysteresis by default. A more
tuned deployment overrides the watermarks directly. This is deliberately the
same ergonomics as `MOONCAKE_DISK_EVICTION_HIGH/LOW_WATERMARK_RATIO`.

### 3.9 Maintenance tick — retry pinned eviction + metrics

`MaybeEvict()` runs inline on the insert path and may stop early when all LRU
candidates are pinned (outstanding caller handles). A periodic
`MaintenanceTick()` retries once those handles have released, and exports
occupancy for observability:

```cpp
void MetadataCache::MaintenanceTick() {
    // Retry eviction: caller handles held during the last sweep may be gone.
    MaybeEvict();
    // Export gauges (wired into master_metric_manager / ha_metric_manager):
    //   metadata_cache_live_bytes
    //   metadata_cache_live_entries
    //   metadata_cache_evictions_total
    //   metadata_cache_lifts_total
    //   metadata_cache_pinned_at_sweep_total
}
```

`MasterService` schedules it on its existing maintenance thread at
`config_.maintenance_interval`. The metrics let an operator verify the
configured budget is actually holding (live_bytes tracks toward high then back
to low as sweeps fire).

## 4. New and modified files

### 4.1 New (C++)

| File | Contents |
|---|---|
| `mooncake-store/include/metadata/cache/rocksdb_store.h` | `MetadataRocksDB` (§3.1) |
| `mooncake-store/include/metadata/cache/key_codec.h` | `MetadataKeyCodec` (§3.2) |
| `mooncake-store/include/metadata/cache/metadata_store.h` | `MetadataStore` (multi-index + batch helpers) |
| `mooncake-store/include/metadata/cache/metadata_cache.h` | `MetadataCache`, `MetadataEntry`, `LruTracker` (§3.4–3.5) |
| `mooncake-store/include/metadata/cache/metadata_merge.h` | `MetadataMergeOperator` (§3.3) |
| `mooncake-store/src/metadata/cache/rocksdb_store.cpp` | open/close, Get/Put/Delete/Write, ScanPrefix |
| `mooncake-store/src/metadata/cache/metadata_store.cpp` | WriteBatch builders for Publish/Erase/Move |
| `mooncake-store/src/metadata/cache/metadata_cache.cpp` | GetOrLift, Publish, Erase, MaybeEvict, MaintenanceTick, occupancy accounting |
| `mooncake-store/src/metadata/cache/metadata_merge.cpp` | merge operator impl |
| `mooncake-store/include/metadata/cache/metadata_cache_config.h` | `MetadataCacheConfig` (§3.8): budgets, watermarks, eviction policy |
| `mooncake-store/src/config/metadata_cache_config.cpp` | `FromEnvironment()`, `ResolveAndValidate()` |
| `mooncake-store/tests/metadata_cache_test.cpp` | ports of `test_rocksdb_*`, `test_engine_load`, + budget/eviction tests |

### 4.2 Modified

| File | Change |
|---|---|
| `mooncake-store/CMakeLists.txt` | `STORE_USE_ROCKSDB` option + link + new sources (mirror `STORE_USE_ETCD` at line 38) |
| `dependencies.sh` | install `librocksdb-dev` |
| `mooncake-common/include/environment_variables.h` | add `MetadataCacheEnvironmentVariables` struct (§3.8) |
| `mooncake-store/include/master_service.h` | add `metadata_cache_` member; `MetadataCacheConfig` field; `MaintenanceTick` wiring |
| `mooncake-store/src/master_service.cpp` | open cache in ctor from config; hook Publish/Erase; add lift fallback in `MetadataAccessorRW/RO` miss path and in `GetAllKeys`/scans; schedule `MaintenanceTick` |

### 4.3 Unchanged

- `ObjectRoute`, `GroupIndex`, `Namespace`, `NamespaceTable` — unchanged (the
  cache is a peer structure, not a modification of the hot route).
- OpLog / `HaKvBackend` / `StandbyMetadataStore` — unchanged.
- Rust store-rs — unchanged.

## 5. Faithfulness to the 3fs mechanism

| Mechanism (3fs) | C++ port | Same? |
|---|---|---|
| One rocksdb, prefix-family keys, WriteBatch atomic | `MetadataRocksDB` + `MetadataKeyCodec` + `WriteBatch` | yes |
| Merge operator for bitset/delta indexes | `MetadataMergeOperator` (group set, count delta) | yes |
| `LockMap<key, Arc<Value>>` cache | striped `shared_mutex` map + `shared_ptr<MetadataEntry>` | yes (shape) |
| Lift on `get` miss, under entry guard | `GetOrLift`, shared-hit / exclusive-miss+recheck | yes |
| Persist-then-cache in `commit` | `Publish` writes batch then inserts | yes |
| Persist-delete-then-drop in `remove` | `Erase` writes batch then drops slot | yes |
| Batch atomic across keys | `PublishBatch` one WriteBatch | yes |
| Restart: empty cache, lazy lift, recover in-flight only | `Open` + `kWriting` scan | yes |
| Unload via refcount drop | `shared_ptr` refcount + watermark eviction sweep | yes (+ configurable budget) |
| Eviction never deletes rocksdb | eviction erases memory slot only | yes |
| Timestamp index for age scan | `kTimestamp` family | yes |
| Bounded, configurable memory occupancy | (3fs: fixed `with_capacity(1<<20)` only) | **C++ addition** (§3.5, §3.8) |

The two deliberate additions over 3fs are the **explicit LRU** (`LruTracker`)
and the **configurable byte+count watermark budgets** (§3.5, §3.8). 3fs relies
on `Arc` refcount alone with a fixed `LockMap` capacity because a chunk read is
short-lived and its `LockMap` is sized at construction. A mooncake metadata
cache runs for weeks with variable-size records and long-lived accessor
handles, so occupancy must be **driven by a configurable budget** with
high/low watermarks — the same convention the rest of mooncake already uses
(`OffsetAllocatorBackendConfig`, `ShardAllocator`, disk-eviction env vars). The
lift/unload contract itself is unchanged: eviction drops only the in-memory
copy; the rocksdb record persists and is re-lifted on next access.

## 6. Risks

- **rocksdb under stripe lock**: 3fs does the Get inside the `LockMap` entry
  guard, which is per-key (cheap). Our stripe is per-shard (1024 shards), so a
  Get under the *exclusive* stripe lock would stall the shard. Mitigation: do
  the Get **before** taking the exclusive lock and recheck after (§3.4 step 2),
  paying a possible duplicate Get under rare contention. This deviates from
  3fs's literal sequence but preserves its contract (lift is lock-local, no
  global lock).
- **Byte accounting drift**: `entry->bytes()` is computed once at construction
  from the serialized payload size + a fixed overhead constant. If the in-memory
  `ObjectMetadata`/`ObjectState` mutate after lift (replica additions, soft-pin
  state), the live byte count can drift from reality. Mitigation: charge the
  *serialized* size (stable, what rocksdb stores) plus the fixed per-entry
  overhead, not the live mutable size; or recompute `bytes()` on publish/erase
  where the mutation happens. Document that `live_bytes_` is an **admission
  estimate**, not an exact RSS — consistent with how `OffsetAllocatorBackendConfig`
  watermarks are estimates.
- **Pinned-under-pressure**: if a workload pins many entries (long accessor
  scopes) the sweep cannot evict them and `live_bytes_` may exceed
  `high_watermark_bytes`. Mitigation: the maintenance tick retries, metrics
  surface `pinned_at_sweep_total`, and an operator can raise the budget or
  shorten accessor scopes. The cache degrades to bounded-by-pinned, never to
  unbounded growth, because new inserts still charge and pinned entries
  eventually release.
- **struct_pack availability**: `MetadataPayload` already serializes with
  `struct_pack` (`master_service.cpp:11993`), so the cache reuses it — no new
  serializer.
- **Double durability**: rocksdb + OpLog. They are independent; a rocksdb
  write failure must not corrupt the hot path. `Publish` throws on rocksdb
  failure *before* touching the cache, so the in-memory `ObjectRoute` and OpLog
  are unaffected (the cache is additive).
- **Merge operator correctness**: the group-membership merge must be
  idempotent and handle the add/remove log; test it directly (port
  `test_rocksdb_invalid_merge`, `rocksdb.rs:264`).

## 7. Phasing

1. **rocksdb wrapper + key codec + merge operator** — `MetadataRocksDB`,
   `MetadataKeyCodec`, `MetadataMergeOperator`; port `test_rocksdb_*`.
2. **`MetadataStore`** — WriteBatch builders for Publish/Erase; port
   `test_meta_store_normal`.
3. **`MetadataCache` lift + persist-then-cache** — `GetOrLift`, `Publish`,
   `Erase`, `PublishBatch`; port `test_engine_load` (write, drop, reopen,
   re-lift, verify).
4. **Configurable memory occupancy** — `MetadataCacheConfig` + env vars
   (`FromEnvironment`, `ResolveAndValidate`), per-entry `bytes()`, atomic
   `live_bytes_`/`live_entries_`, `MaybeEvict` high→low watermark sweep,
   `LruTracker` with `PopColdestEvictable` (pin-aware). Tests: budget holds,
   drives high→low, pinned entries skipped, both budgets independently.
5. **Maintenance + metrics** — `MaintenanceTick`, occupancy/eviction/lift
   gauges wired into `master_metric_manager`.
6. **mooncake integration** — `metadata_cache_` in `MasterService` opened from
   `MetadataCacheConfig`; hook Publish/Erase; lift fallback in
   `MetadataAccessorRW/RO` and `GetAllKeys`; schedule `MaintenanceTick`.
7. **Restart recovery** — `kWriting` scan + lazy lift; integration test
   (crash → reopen → lift → verify budget holds).
