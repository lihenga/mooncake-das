project(MooncakeStore VERSION 2.0.0)

set(MOONCAKE_STORE_INCLUDE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Extract version components for C++ usage
set(MOONCAKE_STORE_VERSION ${PROJECT_VERSION})

# Read the shared dynamic-package base version from mooncake-wheel/pyproject.toml
set(PYPROJECT_TOML_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../mooncake-wheel/pyproject.toml")
if(EXISTS "${PYPROJECT_TOML_PATH}")
    file(READ "${PYPROJECT_TOML_PATH}" PYPROJECT_CONTENT)
    string(REGEX MATCH "base-version = \"([^\"]+)\"" _ "${PYPROJECT_CONTENT}")
    set(MOONCAKE_DISPLAY_VERSION_BASE "${CMAKE_MATCH_1}")
endif()
if(NOT MOONCAKE_DISPLAY_VERSION_BASE)
    message(WARNING "Could not read display version from ${PYPROJECT_TOML_PATH}; falling back to MOONCAKE_STORE_VERSION")
    set(MOONCAKE_DISPLAY_VERSION_BASE "${MOONCAKE_STORE_VERSION}")
endif()

# Get short git commit hash for display
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE GIT_SHORT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()
if(NOT GIT_SHORT_HASH)
    set(GIT_SHORT_HASH "unknown")
endif()
set(MOONCAKE_DISPLAY_VERSION "${MOONCAKE_DISPLAY_VERSION_BASE} (git: ${GIT_SHORT_HASH})")

configure_file(include/version.h.in include/version.h @ONLY)

if (STORE_USE_ETCD)
    set(ETCD_WRAPPER_INCLUDE ${CMAKE_CURRENT_BINARY_DIR}/../mooncake-common/etcd/)
    set(ETCD_WRAPPER_LIB ${CMAKE_CURRENT_BINARY_DIR}/../mooncake-common/etcd/libetcd_wrapper.so)
endif()

if (STORE_USE_K8S_LEASE)
    set(K8S_LEASE_WRAPPER_INCLUDE ${CMAKE_CURRENT_BINARY_DIR}/../mooncake-common/k8s-lease/)
    set(K8S_LEASE_WRAPPER_LIB ${CMAKE_CURRENT_BINARY_DIR}/../mooncake-common/k8s-lease/libk8s_lease_wrapper.so)
endif()

# Optional rocksdb-backed metadata cache (PoC). When enabled, the prebuilt
# rocksdb from the 3fs checkout is used as a plain imported static library
# (its exported RocksDBConfig.cmake pulls in many optional dependencies that
# are not all present here, so we import the lib + headers directly).
option(STORE_USE_ROCKSDB "Enable rocksdb-backed metadata cache" OFF)
if (STORE_USE_ROCKSDB)
    set(_3FS_ROCKSDB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../3fs")
    set(_3FS_ROCKSDB_INCLUDE "${_3FS_ROCKSDB_DIR}/third_party/rocksdb/include")
    set(_3FS_ROCKSDB_LIB "${_3FS_ROCKSDB_DIR}/build/third_party/rocksdb/librocksdb.a")
    if (EXISTS "${_3FS_ROCKSDB_INCLUDE}/rocksdb/db.h" AND EXISTS "${_3FS_ROCKSDB_LIB}")
        if (NOT TARGET RocksDB::rocksdb)
            add_library(RocksDB::rocksdb STATIC IMPORTED)
            set_target_properties(RocksDB::rocksdb PROPERTIES
                IMPORTED_LOCATION "${_3FS_ROCKSDB_LIB}"
                INTERFACE_INCLUDE_DIRECTORIES "${_3FS_ROCKSDB_INCLUDE}"
                # 3fs builds rocksdb with ROCKSDB_NAMESPACE=rocksdb_internal, so
                # consumers must compile with the same define or the headers'
                # `namespace ROCKSDB_NAMESPACE {` resolves to a different name
                # than the symbols in the archive.
                INTERFACE_COMPILE_DEFINITIONS "ROCKSDB_NAMESPACE=rocksdb_internal")
            # rocksdb static link needs these system libs (present on the image).
            find_library(GFLAGS_LIB gflags REQUIRED)
            find_library(LZ4_LIB lz4 REQUIRED)
            find_library(ZSTD_LIB zstd REQUIRED)
            find_library(SNAPPY_LIB snappy REQUIRED)
            find_library(Z_LIB z REQUIRED)
            find_library(BZ2_LIB bz2 REQUIRED)
            find_library(JEMALLOC_LIB jemalloc PIC)
            # 3fs builds rocksdb with ROCKSDB_IOURING_PRESENT, so the archive
            # references io_uring_* symbols from liburing; link it.
            find_library(URING_LIB uring)
            set(_ROCKSDB_LINK_LIBS
                ${GFLAGS_LIB} ${LZ4_LIB} ${ZSTD_LIB} ${SNAPPY_LIB} ${Z_LIB} ${BZ2_LIB})
            if (JEMALLOC_LIB)
                list(APPEND _ROCKSDB_LINK_LIBS ${JEMALLOC_LIB})
            endif()
            if (URING_LIB)
                list(APPEND _ROCKSDB_LINK_LIBS ${URING_LIB})
            endif()
            set_target_properties(RocksDB::rocksdb PROPERTIES
                INTERFACE_LINK_LIBRARIES "${_ROCKSDB_LINK_LIBS}")
        endif()
        message(STATUS "rocksdb metadata cache: enabled (3fs prebuilt static lib)")
        set(MOONCAKE_ROCKSDB_TARGET RocksDB::rocksdb)
    else()
        message(WARNING "STORE_USE_ROCKSDB requested but 3fs prebuilt rocksdb "
                        "not found at ${_3FS_ROCKSDB_DIR}; metadata cache will "
                        "use NullMetadataBackingStore")
        set(STORE_USE_ROCKSDB OFF)
    endif()
endif()

if(TARGET Mooncake::liburing)
  message(STATUS "io_uring: Enabled for mooncake_store")
else()
  message(STATUS "io_uring: Disabled (liburing not found)")
endif()

if(STORE_USE_REDIS)
  message(STATUS "Redis HA backend: Enabled")
endif()

if (NOT STORE_USE_ETCD AND NOT STORE_USE_REDIS AND NOT STORE_USE_K8S_LEASE)
    message(STATUS "Store HA backends are disabled")
endif()

# Add subdirectories
add_subdirectory(src)

if (STORE_USE_ETCD)
    add_subdirectory(tools)
endif()

# Test-only private access support, also used by the eviction benchmark. Never
# link this library into the production master service.
if(BUILD_UNIT_TESTS OR BUILD_BENCHMARK)
  add_library(master_service_test_peer STATIC
              tests/master_service/master_service_test_peer.cpp)
  target_include_directories(master_service_test_peer
                             PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(master_service_test_peer PUBLIC mooncake_store)
endif()

if (BUILD_UNIT_TESTS)
    add_subdirectory(tests)
endif()

if (BUILD_BENCHMARK)
    add_subdirectory(benchmarks)
endif()
