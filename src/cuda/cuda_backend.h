#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vanity_pattern.h"

using Bytes32 = std::array<uint8_t, 32>;

// Bytes of an ssh-mldsa44-ed25519 public key blob before the Ed25519 public
// key that ends it (Mldsa44Key::public_blob_prefix). The device hash is laid
// out for exactly this size.
inline constexpr size_t kHybridPrefixSize = 1339;

struct CudaLaunchResult {
    bool found = false;
    Bytes32 seed{};
    Bytes32 public_key{};
};

// Thin wrapper around the CUDA kernels. Every method throws std::runtime_error
// on CUDA errors. Calls select the associated device and must not overlap on
// the same instance. Use only one active search instance per device: the seed,
// pattern and hybrid prefix constants are shared by all kernels on that device.
class CudaBackend {
   public:
    static int device_count();

    explicit CudaBackend(int device);
    ~CudaBackend();
    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    [[nodiscard]] std::string device_name() const;
    // Human-readable description of the kernel configuration
    [[nodiscard]] std::string config_summary() const;
    // Keys searched by one launch with the criteria last set
    [[nodiscard]] uint64_t keys_per_launch(uint32_t batches) const;

    // Criteria of the following launches. Without hybrid_prefix the keys are
    // ssh-ed25519. With it they are ssh-mldsa44-ed25519 keys whose blob is
    // hybrid_prefix followed by the Ed25519 public key, and the criteria may
    // hold only fingerprint patterns. A refused call leaves the previous
    // criteria in place: it throws std::invalid_argument for public key
    // patterns with hybrid_prefix and std::runtime_error if hybrid_prefix is
    // not kHybridPrefixSize bytes or a pattern cannot be encoded.
    void
    set_criteria(const VanityCriteria& criteria, std::optional<std::string_view> hybrid_prefix);

    // Derive the Ed25519 public keys of the given seeds on the GPU
    std::vector<Bytes32> compute_public_keys(const std::vector<Bytes32>& seeds);

    // Run one synchronous search launch with the criteria last set. Every
    // thread derives `batches` batches of keys from seeds obtained by mixing a
    // unique counter into base_seed.
    CudaLaunchResult launch(const Bytes32& base_seed, uint32_t batches);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
