// Unit tests for the PoC rocksdb-backed metadata cache backing store.
//
// Verifies the MetadataBackingStore contract (Get/Put/Erase/ScanTenant/Count)
// directly against RocksdbMetadataBackingStore, plus the round-trip semantics
// the ObjectRoute lift path relies on: a Put makes a key Get-able, an Erase
// makes it absent, and Count tracks inserts vs overwrites. This is the core of
// the "mem+rocksdb" mechanism without needing a full MasterService (which
// requires etcd/segments).

#include <glog/logging.h>
#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "metadata/backing_store.h"
#include "metadata/metadata_cache_config.h"
#include "metadata/rocksdb_metadata_backing.h"

namespace mooncake::route {
namespace {

class MetadataBackingTest : public ::testing::Test {
   protected:
    void SetUp() override {
        tmp_dir_ = std::filesystem::temp_directory_path() /
                   ("mooncake-meta-cache-test-" +
                    std::to_string(::getpid()) + "-" +
                    std::to_string(counter_++));
        std::filesystem::create_directories(tmp_dir_);
        cfg_.enabled = true;
        cfg_.rocksdb_path = tmp_dir_.string();
        cfg_.rocksdb_read_only = false;
        store_ = RocksdbMetadataBackingStore::Open(cfg_);
        ASSERT_NE(store_, nullptr);
    }
    void TearDown() override {
        store_.reset();
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir_, ec);
    }

    MetadataCacheConfig cfg_;
    std::unique_ptr<RocksdbMetadataBackingStore> store_;
    std::filesystem::path tmp_dir_;
    static inline int counter_ = 0;
};

TEST_F(MetadataBackingTest, PutGetEraseRoundTrip) {
    const std::string tenant = "t1";
    store_->Put(tenant, "key1", "payload1");
    auto v = store_->Get(tenant, "key1");
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, "payload1");

    // Absent key.
    EXPECT_FALSE(store_->Get(tenant, "missing").has_value());

    // Overwrite.
    store_->Put(tenant, "key1", "payload1-v2");
    v = store_->Get(tenant, "key1");
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, "payload1-v2");

    // Erase.
    store_->Erase(tenant, "key1");
    EXPECT_FALSE(store_->Get(tenant, "key1").has_value());
}

TEST_F(MetadataBackingTest, CountTracksInsertsNotOverwrites) {
    const std::string tenant = "t2";
    EXPECT_EQ(store_->Count(tenant), 0u);
    store_->Put(tenant, "a", "x");
    store_->Put(tenant, "b", "y");
    store_->Put(tenant, "c", "z");
    EXPECT_EQ(store_->Count(tenant), 3u);
    // Overwrite must NOT bump the count.
    store_->Put(tenant, "a", "x2");
    EXPECT_EQ(store_->Count(tenant), 3u);
    // Erase decrements.
    store_->Erase(tenant, "b");
    EXPECT_EQ(store_->Count(tenant), 2u);
}

TEST_F(MetadataBackingTest, ScanTenantListsAllKeys) {
    const std::string tenant = "t3";
    store_->Put(tenant, "alpha", "1");
    store_->Put(tenant, "beta", "2");
    store_->Put(tenant, "gamma", "3");
    // A different tenant's keys must not appear.
    store_->Put("other", "delta", "4");

    std::vector<std::pair<std::string, std::string>> seen;
    size_t n = store_->ScanTenant(tenant, [&](std::string_view key,
                                              std::string_view payload) {
        seen.emplace_back(std::string(key), std::string(payload));
        return true;
    });
    EXPECT_EQ(n, 3u);
    EXPECT_EQ(seen.size(), 3u);
    // Each expected key is present with its payload.
    bool found_alpha = false, found_beta = false, found_gamma = false;
    for (const auto& [k, p] : seen) {
        if (k == "alpha") { EXPECT_EQ(p, "1"); found_alpha = true; }
        if (k == "beta")  { EXPECT_EQ(p, "2"); found_beta = true; }
        if (k == "gamma") { EXPECT_EQ(p, "3"); found_gamma = true; }
        EXPECT_NE(k, "delta");  // cross-tenant isolation
    }
    EXPECT_TRUE(found_alpha && found_beta && found_gamma);
}

TEST_F(MetadataBackingTest, ScanStopsEarlyOnFalse) {
    const std::string tenant = "t4";
    for (int i = 0; i < 10; ++i) {
        store_->Put(tenant, std::to_string(i), std::to_string(i));
    }
    size_t seen = 0;
    store_->ScanTenant(tenant, [&](std::string_view, std::string_view) {
        ++seen;
        return seen < 3;  // stop after 3
    });
    EXPECT_EQ(seen, 3u);
}

TEST_F(MetadataBackingTest, PersistsAcrossReopen) {
    const std::string tenant = "t5";
    store_->Put(tenant, "persistent_key", "persistent_value");
    store_->Erase(tenant, "ephemeral");
    store_.reset();  // close

    // Reopen the same path and verify durability (restart recovery, req c).
    store_ = RocksdbMetadataBackingStore::Open(cfg_);
    ASSERT_NE(store_, nullptr);
    auto v = store_->Get(tenant, "persistent_key");
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, "persistent_value");
    EXPECT_FALSE(store_->Get(tenant, "ephemeral").has_value());
    EXPECT_EQ(store_->Count(tenant), 1u);
}

TEST(NullBackingTest, NullStoreIsNoOp) {
    NullMetadataBackingStore null;
    EXPECT_FALSE(null.Get("t", "k").has_value());
    null.Put("t", "k", "v");  // no throw
    null.Erase("t", "k");
    EXPECT_EQ(null.ScanTenant("t", [](auto, auto) { return true; }), 0u);
    EXPECT_EQ(null.Count("t"), 0u);
}

// Verifies the directory-auto-create fix: a path whose parents do not exist
// must be created recursively (rocksdb's create_if_missing only makes the
// leaf, not parents).
TEST(RocksdbPathTest, CreatesMissingParentDirectories) {
    MetadataCacheConfig cfg;
    cfg.enabled = true;
    // A deeply nested path that does not exist yet.
    const auto base = std::filesystem::temp_directory_path() /
                      ("mooncake-nested-test-" + std::to_string(::getpid()));
    cfg.rocksdb_path = (base / "a" / "b" / "c" / "metadata-cache").string();
    ASSERT_FALSE(std::filesystem::exists(base));
    auto store = RocksdbMetadataBackingStore::Open(cfg);
    ASSERT_NE(store, nullptr);
    // A Put must work immediately (the dir was created).
    store->Put("t", "k", "v");
    auto v = store->Get("t", "k");
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, "v");
    store.reset();
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    // base must have been created by Open.
    EXPECT_FALSE(std::filesystem::exists(base));
}

}  // namespace
}  // namespace mooncake::route
