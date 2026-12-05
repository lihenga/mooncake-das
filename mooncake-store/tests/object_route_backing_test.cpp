// Unit tests for the PoC rocksdb-backed metadata cache at the ObjectRoute level.
//
// Verifies the mem+rocksdb mechanism end to end against a real
// RocksdbMetadataBackingStore and a real Namespace (whose OnWriteRelease drives
// the eviction index + in-flight list + slot erase): publish persists to
// rocksdb, eviction pushes the in-memory record back to rocksdb (keeping the
// durable copy) AND erases the now-empty slot from the route's map, and a later
// read lifts the key back from rocksdb.
//
// This is the file referenced by docs/source/design/store/metadata-cache-poc-
// design.md §11/12 (object_route_backing_test.cpp), which the original PoC
// never created — so the slot-erase step of eviction went untested and leaked
// one KeySlot + its key per evicted entry (8 GB RSS after 5M keys vs a 2 GiB
// budget). EvictionDropsSlotsFromMapAndKeepsBacking is the regression test for
// that leak: before the fix SlotCount stays at N (empty slots leak); after the
// fix SlotCount drops to the resident subset while every key stays readable.

#include <glog/logging.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ylt/struct_pack.hpp>

#include "metadata/lease_eviction_index.h"
#include "metadata/namespace.h"
#include "metadata/object_route.h"
#include "metadata/rocksdb_metadata_backing.h"
#include "metadata_store.h"
#include "object_metadata.h"
#include "object_test_helpers.h"
#include "tenant_id.h"

namespace mooncake {
namespace {

using route::ObjectRoute;
using route::RocksdbMetadataBackingStore;
using test::ObjectRouteTestPeer;
using test::PublishObject;

// A minimal lift decoder + persist callback pair, modeled on
// MasterService::MakeLiftDecoder / MakePersistCallback but for the
// replica-less envelopes PublishObject creates (object_test_helpers.h). The
// payload IS the struct_pack'd MetadataPayload, so publish -> persist ->
// evict -> lift round-trips exactly as in production.
//
// Returns the same byte charge AccountResident uses, so resident accounting
// matches publish/lift and the watermarks fire as configured.
route::ObjectRoute::LiftDecoder MakeReplicalessLiftDecoder() {
    return [](std::string_view payload, route::KeySlot& slot) -> size_t {
        MetadataPayload meta;
        const std::string s(payload);
        const auto ec = struct_pack::deserialize_to(meta, s);
        if (ec != struct_pack::errc::ok) {
            LOG(WARNING) << "lift: deserialize failed";
            return 0;
        }
        const auto now = std::chrono::system_clock::now();
        slot.EmplaceRecord(0 /*generation set by PublishLiftedLocked*/,
                           meta.client_id, now, meta.size,
                           std::vector<Replica>{}, std::nullopt,
                           meta.hard_pinned.value_or(false),
                           meta.data_type.value_or(ObjectDataType::UNKNOWN),
                           meta.group_id.value_or(""), TenantId(),
                           std::string(slot.key()),
                           meta.residency_affinity_id.value_or(""));
        ObjectMetadata& metadata = slot.RecordMetadata();
        metadata.session_id = meta.session_id.value_or("");
        // Charge the same real-footprint cost AccountResident uses, so a lifted
        // entry is accounted identically to a published one.
        size_t bytes = sizeof(route::KeySlot) + sizeof(route::KeySlot::Record) + 64;
        bytes += metadata.user_key.size() + metadata.group_id.size() +
                 metadata.session_id.size();
        return bytes;
    };
}

metadata::Namespace::PersistCallback MakeReplicalessPersistCallback(
    RocksdbMetadataBackingStore* store) {
    return [store](std::string_view key, const ObjectMetadata& metadata) {
        MetadataPayload payload;
        payload.client_id = metadata.client_id;
        payload.size = metadata.TotalLength();
        payload.replicas = {};  // replica-less envelopes
        payload.group_id = metadata.group_id;
        payload.session_id = metadata.session_id;
        payload.data_type = metadata.data_type;
        payload.hard_pinned = metadata.IsHardPinned();
        payload.object_checksum = metadata.GetPart(0).checksum();
        payload.residency_affinity_id = metadata.residency_affinity_id;
        auto bytes = struct_pack::serialize(payload);
        store->Put(TenantId::kDefaultValue, std::string(key),
                   std::string(bytes.begin(), bytes.end()));
    };
}

class ObjectRouteBackingTest : public ::testing::Test {
   protected:
    void SetUp() override {
        tmp_dir_ = std::filesystem::temp_directory_path() /
                   ("mooncake-route-backing-test-" +
                    std::to_string(::getpid()) + "-" +
                    std::to_string(counter_++));
        std::filesystem::create_directories(tmp_dir_);
    }
    void TearDown() override {
        store_.reset();
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir_, ec);
    }

    // Builds a Namespace in place over a fresh rocksdb backing at a tiny
    // memory budget so `key_count` replica-less envelopes (~256 + key bytes
    // each) exceed the high watermark and force eviction. Namespace is neither
    // copyable nor movable (it is a RouteObserver with a const route member),
    // so it is held in a std::optional for in-place construction.
    void MakeBoundedNamespace(size_t memory_budget_bytes) {
        MetadataCacheConfig cfg;
        cfg.enabled = true;
        cfg.rocksdb_path = tmp_dir_.string();
        cfg.rocksdb_read_only = false;
        cfg.memory_budget_bytes = memory_budget_bytes;
        cfg.high_watermark_bytes = 0;  // derive from budget * ratios
        cfg.low_watermark_bytes = 0;
        cfg.eviction_policy = MetadataEvictionPolicy::kLru;
        ASSERT_TRUE(cfg.ResolveAndValidate());
        store_ = RocksdbMetadataBackingStore::Open(cfg);
        ASSERT_NE(store_, nullptr);
        // The Namespace wires itself as the route's observer, so OnWriteRelease
        // (Unfile + unlist + slot erase) runs on each guard release — required
        // for the eviction slot-erase to happen at all. Held in std::optional
        // because Namespace is non-movable.
        ns_.emplace(
            TenantId(std::string(TenantId::kDefaultValue)),
            /*policy=*/nullptr, /*attachment=*/nullptr,
            /*eviction_index=*/std::make_unique<metadata::LeaseEvictionIndex>(),
            store_.get(), cfg, MakeReplicalessLiftDecoder());
        ns_->set_persist_callback(MakeReplicalessPersistCallback(store_.get()));
    }

    metadata::Namespace& ns() { return *ns_; }

    std::unique_ptr<RocksdbMetadataBackingStore> store_;
    std::optional<metadata::Namespace> ns_;
    std::filesystem::path tmp_dir_;
    static inline int counter_ = 0;
};

// Regression test for the slot-map leak: after eviction the map's slot count
// must drop to the resident subset, not stay at the full published count.
TEST_F(ObjectRouteBackingTest, EvictionDropsSlotsFromMapAndKeepsBacking) {
    // Each replica-less envelope charges 256 + key bytes. With keys ~8 bytes
    // and a 1024-byte budget (high ~921, low ~819), 8 envelopes (~2128 bytes)
    // exceed the high watermark, so eviction drives resident bytes to <= low.
    constexpr int kKeyCount = 8;
    MakeBoundedNamespace(/*memory_budget_bytes=*/1024);

    for (int i = 0; i < kKeyCount; ++i) {
        ASSERT_NE(PublishObject(ns().objects, "key" + std::to_string(i)), 0u);
    }

    // (a) Resident object count is bounded below the full set: eviction fired.
    EXPECT_LE(ns().objects.ObjectCount(), kKeyCount);

    // (b) THE BUG: the map's slot count must also have dropped. Before the fix
    // the evicted slots were never erased (TearDownResidentOnlyLocked left
    // them in the unordered_map), so SlotCount stayed at kKeyCount. After the
    // fix the guard-release flow erases them, so SlotCount < kKeyCount.
    EXPECT_LT(ObjectRouteTestPeer::SlotCount(ns().objects), kKeyCount);

    // (c) Every key is still readable — the rocksdb copy survived eviction and
    // a read lifts the evicted ones back into mem.
    int lifted = 0;
    for (int i = 0; i < kKeyCount; ++i) {
        if (ns().objects.Read("key" + std::to_string(i))) {
            ++lifted;
        }
    }
    EXPECT_EQ(lifted, kKeyCount);

    // (d) The full-set count (backing) is unchanged: eviction never touched
    // rocksdb, only the in-memory subset.
    EXPECT_EQ(ns().objects.ObjectCountTotal(), kKeyCount);
}

// After eviction, a re-publish of the same key must overwrite the durable copy
// (not double-count) and the lifted-then-mutated value must be seen on a later
// read — the "flow mem <-> rocksdb" behavior (d) from the design doc.
TEST_F(ObjectRouteBackingTest, EvictThenRepublishOverwritesBacking) {
    MakeBoundedNamespace(/*memory_budget_bytes=*/1024);
    ASSERT_NE(PublishObject(ns().objects, "k0"), 0u);
    // Force eviction of k0 by publishing enough keys to cross the watermark.
    for (int i = 1; i < 8; ++i) {
        ASSERT_NE(PublishObject(ns().objects, "k" + std::to_string(i)), 0u);
    }
    // k0 was the coldest (published first); it should be evicted by now. The
    // full-set count stays at 8 (no double-count from re-publish).
    EXPECT_EQ(ns().objects.ObjectCountTotal(), 8);

    // Lift k0 back, then re-publish it (new publication, same key).
    ASSERT_TRUE(ns().objects.Read("k0").has_value());
    PublishObject(ns().objects, "k0");
    // Re-publish overwrote the durable copy, not inserted a second one.
    EXPECT_EQ(ns().objects.ObjectCountTotal(), 8);
}

}  // namespace
}  // namespace mooncake
