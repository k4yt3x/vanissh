#pragma once

// Pattern matching on the device against the base64 form of the public key
// and against its SHA-256 fingerprint, for ssh-ed25519 keys and for
// ssh-mldsa44-ed25519 keys. Included by the backend and by the unit tests:
// everything here, including the constant memory, is local to the including
// translation unit.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#include <cuda_runtime.h>

#include "cuda_backend.h"
#include "ed25519.cuh"
#include "vanity_pattern.h"

namespace {

constexpr int kKeyChars = static_cast<int>(kKeyTarget.length);
constexpr int kKeyFixedChars = static_cast<int>(kKeyTarget.prefix_offset);
constexpr int kFingerprintChars = static_cast<int>(kFingerprintTarget.length);
constexpr int kMaxPatternLen = kKeyChars;
constexpr char kBase64Alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

// Strings the patterns are matched against, and the parts of a pattern
enum Target : int {
    kTargetKey,
    kTargetFingerprint,
    kTargets
};
enum Kind : int {
    kKindPrefix,
    kKindSuffix,
    kKindContains,
    kKinds
};

// Search criteria encoded for the device
struct PatternTable {
    // Base64 sextet codes, [target][kind][variant][i]. Variant 1 holds the
    // alternate-case code for case-insensitive matching (same as variant 0
    // otherwise).
    uint8_t codes[kTargets][kKinds][2][kMaxPatternLen];
    int lengths[kTargets][kKinds];
    // Whether any fingerprint pattern is set; the fingerprint is only hashed then.
    int match_fingerprint;
};

__constant__ PatternTable c_patterns;

// Sextet codes of the 24 base64 characters that only depend on the 18
// constant header bytes of the blob: "AAAAC3NzaC1lZDI1NTE5AAAA".
__constant__ uint8_t c_fixed_sextets[24] = {0,  0, 0, 0,  2,  55, 13, 51, 26, 2, 53, 37,
                                            25, 3, 8, 53, 13, 19, 4,  57, 0,  0, 0,  0};

// The SHA-256 of an ssh-mldsa44-ed25519 blob, kHybridPrefixSize bytes fixed
// by the ML-DSA-44 key followed by the 32-byte Ed25519 key, starts with 20
// blocks of prefix bytes alone. The 21st block holds the other 59 prefix
// bytes and the first 5 key bytes; the 22nd the other 27 key bytes and the
// padding.
constexpr int kHybridMidstateBlocks = 20;
constexpr int kHybridBlobBytes = static_cast<int>(kHybridPrefixSize) + 32;
static_assert(
    kHybridPrefixSize == 64 * kHybridMidstateBlocks + 59,
    "sha256_hybrid_blob is laid out for this prefix size"
);

// Hash of the prefix of the current hybrid key
struct HybridHash {
    // SHA-256 state after the first kHybridMidstateBlocks blocks
    uint32_t midstate[8];
    // Big-endian message words of the next block: 14 words of prefix bytes,
    // then the last three prefix bytes above a zero byte for the key
    uint32_t block[15];
};

__constant__ HybridHash c_hybrid;

// ---------------------------------------------------------------------------
// Device code
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool sextet_matches(uint8_t v, int target, int kind, int i) {
    return v == c_patterns.codes[target][kind][0][i] || v == c_patterns.codes[target][kind][1][i];
}

// Base64 sextets of N bytes: four per group of three bytes, plus two or three
// for a partial last group, as the encoder produces them before any '='.
template <int N>
__device__ __forceinline__ void to_sextets(const uint8_t bytes[N], uint8_t* sx) {
#pragma unroll
    for (int t = 0; t < N / 3; ++t) {
        const uint32_t b0 = bytes[3 * t], b1 = bytes[3 * t + 1], b2 = bytes[3 * t + 2];
        sx[4 * t] = static_cast<uint8_t>(b0 >> 2);
        sx[4 * t + 1] = static_cast<uint8_t>(((b0 & 3) << 4) | (b1 >> 4));
        sx[4 * t + 2] = static_cast<uint8_t>(((b1 & 15) << 2) | (b2 >> 6));
        sx[4 * t + 3] = static_cast<uint8_t>(b2 & 63);
    }
    constexpr int kTail = 4 * (N / 3);
    if constexpr (N % 3 == 2) {
        const uint32_t b0 = bytes[N - 2], b1 = bytes[N - 1];
        sx[kTail] = static_cast<uint8_t>(b0 >> 2);
        sx[kTail + 1] = static_cast<uint8_t>(((b0 & 3) << 4) | (b1 >> 4));
        sx[kTail + 2] = static_cast<uint8_t>((b1 & 15) << 2);
    } else if constexpr (N % 3 == 1) {
        const uint32_t b0 = bytes[N - 1];
        sx[kTail] = static_cast<uint8_t>(b0 >> 2);
        sx[kTail + 1] = static_cast<uint8_t>((b0 & 3) << 4);
    }
}

// Checks the sextets of one target string against its patterns.
__device__ __forceinline__ bool
matches_target(const uint8_t* sx, int length, int prefix_offset, int target) {
    const int prefix_len = c_patterns.lengths[target][kKindPrefix];
    for (int i = 0; i < prefix_len; ++i) {
        if (!sextet_matches(sx[prefix_offset + i], target, kKindPrefix, i)) {
            return false;
        }
    }

    const int suffix_len = c_patterns.lengths[target][kKindSuffix];
    for (int i = 0; i < suffix_len; ++i) {
        if (!sextet_matches(sx[length - suffix_len + i], target, kKindSuffix, i)) {
            return false;
        }
    }

    const int contains_len = c_patterns.lengths[target][kKindContains];
    if (contains_len > 0) {
        bool found = false;
        for (int pos = 0; pos + contains_len <= length && !found; ++pos) {
            bool ok = true;
            for (int i = 0; i < contains_len && ok; ++i) {
                ok = sextet_matches(sx[pos + i], target, kKindContains, i);
            }
            found = ok;
        }
        if (!found) {
            return false;
        }
    }

    return true;
}

// Checks the base64 form of the public key blob against the key patterns.
__device__ __forceinline__ bool matches_key(const uint32_t pk[8]) {
    // The blob is 51 bytes; the first 18 are constant and the 19th (0x20, the
    // key length) shares a base64 group with the first two key bytes.
    uint8_t sx[kKeyChars];
#pragma unroll
    for (int i = 0; i < 24; ++i) {
        sx[i] = c_fixed_sextets[i];
    }
    uint8_t bytes[33];
    bytes[0] = 0x20;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        bytes[1 + i] = static_cast<uint8_t>(pk[i >> 2] >> (8 * (i & 3)));
    }
    to_sextets<33>(bytes, sx + 24);
    return matches_target(sx, kKeyChars, kKeyFixedChars, kTargetKey);
}

// Checks a SHA-256 digest (big-endian words) against the fingerprint patterns.
__device__ __forceinline__ bool matches_digest(const uint32_t digest[8]) {
    uint8_t bytes[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        bytes[i] = static_cast<uint8_t>(digest[i >> 2] >> (24 - 8 * (i & 3)));
    }
    uint8_t sx[kFingerprintChars];
    to_sextets<32>(bytes, sx);
    return matches_target(sx, kFingerprintChars, 0, kTargetFingerprint);
}

// Checks the SHA-256 fingerprint of the key against the fingerprint patterns.
__device__ __forceinline__ bool matches_fingerprint(const uint32_t pk[8]) {
    uint32_t digest[8];
    ed25519::sha256_pubkey_blob(pk, digest);
    return matches_digest(digest);
}

// The key is checked first because its sextets come for free, so with a key
// pattern the fingerprint is only hashed for the rare keys that pass.
__device__ __forceinline__ bool matches_criteria(const uint32_t pk[8]) {
    return matches_key(pk) && (!c_patterns.match_fingerprint || matches_fingerprint(pk));
}

// pk: Ed25519 public key as little-endian words. digest: SHA-256 of the
// ssh-mldsa44-ed25519 blob it completes, the prefix in c_hybrid, as
// big-endian words like sha256_pubkey_blob.
__device__ __forceinline__ void sha256_hybrid_blob(const uint32_t pk[8], uint32_t digest[8]) {
    // The key starts at byte 3 of a message word, as in the ssh-ed25519 blob.
    uint32_t key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        key[i] = ed25519::bswap32(pk[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        digest[i] = c_hybrid.midstate[i];
    }

    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 14; ++i) {
        w[i] = c_hybrid.block[i];
    }
    w[14] = c_hybrid.block[14] | (key[0] >> 24);
    w[15] = __funnelshift_l(key[1], key[0], 8);
    ed25519::sha256_compress(digest, w);

#pragma unroll
    for (int i = 0; i < 6; ++i) {
        w[i] = __funnelshift_l(key[i + 2], key[i + 1], 8);
    }
    w[6] = (key[7] << 8) | 0x80u;  // last three key bytes, terminator
#pragma unroll
    for (int i = 7; i < 15; ++i) {
        w[i] = 0;
    }
    w[15] = kHybridBlobBytes * 8;  // message length in bits
    ed25519::sha256_compress(digest, w);
}

// The criteria of a hybrid key, which may only hold fingerprint patterns
__device__ __forceinline__ bool matches_hybrid_criteria(const uint32_t pk[8]) {
    uint32_t digest[8];
    sha256_hybrid_blob(pk, digest);
    return matches_digest(digest);
}

// Big-endian message words of the blocks before the hybrid midstate
struct HybridMidstateBlocks {
    uint32_t words[16 * kHybridMidstateBlocks];
};

__device__ uint32_t g_hybrid_midstate[8];

__global__ void hybrid_midstate_kernel(const HybridMidstateBlocks blocks) {
    uint32_t state[8];
    ed25519::sha256_init(state);
    for (int block = 0; block < kHybridMidstateBlocks; ++block) {
        uint32_t w[16];
        for (int i = 0; i < 16; ++i) {
            w[i] = blocks.words[16 * block + i];
        }
        ed25519::sha256_compress(state, w);
    }
    for (int i = 0; i < 8; ++i) {
        g_hybrid_midstate[i] = state[i];
    }
}

// ---------------------------------------------------------------------------
// Host code
// ---------------------------------------------------------------------------

uint8_t base64_index(char c) {
    const char* pos = std::strchr(kBase64Alphabet, c);
    if (c == '\0' || pos == nullptr) {
        throw std::runtime_error(std::string("invalid base64 character '") + c + "'");
    }
    return static_cast<uint8_t>(pos - kBase64Alphabet);
}

// Encodes the criteria for the device; throws std::runtime_error if a pattern
// cannot be encoded or is longer than the string it is matched against.
PatternTable encode_criteria(const VanityCriteria& criteria) {
    PatternTable table{};
    const VanityPattern* patterns[kTargets] = {&criteria.key, &criteria.fingerprint};
    const VanityTarget targets[kTargets] = {kKeyTarget, kFingerprintTarget};
    for (int target = 0; target < kTargets; ++target) {
        const VanityPattern& pattern = *patterns[target];
        const std::string* parts[kKinds] = {&pattern.prefix, &pattern.suffix, &pattern.contains};
        for (int kind = 0; kind < kKinds; ++kind) {
            const std::string& part = *parts[kind];
            const size_t max_length = kind == kKindPrefix
                                          ? targets[target].length - targets[target].prefix_offset
                                          : targets[target].length;
            if (part.size() > max_length) {
                throw std::runtime_error("pattern is longer than the string it is matched against");
            }
            table.lengths[target][kind] = static_cast<int>(part.size());
            for (size_t i = 0; i < part.size(); ++i) {
                const char c = part[i];
                char alt = c;
                if (criteria.case_insensitive) {
                    if (c >= 'a' && c <= 'z') {
                        alt = static_cast<char>(c - 'a' + 'A');
                    } else if (c >= 'A' && c <= 'Z') {
                        alt = static_cast<char>(c - 'A' + 'a');
                    }
                }
                table.codes[target][kind][0][i] = base64_index(c);
                table.codes[target][kind][1][i] = base64_index(alt);
            }
        }
    }
    table.match_fingerprint = criteria.fingerprint.empty() ? 0 : 1;
    return table;
}

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error (") + what + "): " + cudaGetErrorString(err)
        );
    }
}

// Copies encoded criteria to the current device
void upload_patterns(const PatternTable& table) {
    check(cudaMemcpyToSymbol(c_patterns, &table, sizeof(table)), "cudaMemcpyToSymbol patterns");
}

// Hashes the blob prefix of a hybrid key into c_hybrid on the current device.
// Throws std::runtime_error, before touching the device, if the prefix is not
// kHybridPrefixSize bytes.
void upload_hybrid_prefix(std::string_view prefix) {
    if (prefix.size() != kHybridPrefixSize) {
        throw std::runtime_error(
            "hybrid public key prefix has " + std::to_string(prefix.size()) + " bytes, expected " +
            std::to_string(kHybridPrefixSize)
        );
    }

    HybridMidstateBlocks blocks;
    HybridHash hash{};
    constexpr size_t kMidstateWords = sizeof(blocks.words) / sizeof(uint32_t);
    // Big-endian message words; the low byte of the last one is the key's
    uint32_t words[(kHybridPrefixSize + 3) / 4] = {};
    static_assert(
        sizeof(words) == sizeof(blocks.words) + sizeof(hash.block),
        "the prefix words must fill the midstate blocks and HybridHash::block"
    );
    for (size_t i = 0; i < prefix.size(); ++i) {
        words[i / 4] |= static_cast<uint32_t>(static_cast<uint8_t>(prefix[i]))
                        << (24 - 8 * (i % 4));
    }
    std::memcpy(blocks.words, words, sizeof(blocks.words));
    std::memcpy(hash.block, words + kMidstateWords, sizeof(hash.block));

    // OpenSSL has no supported way to export a SHA-256 midstate, so the
    // device computes it with the compression routine the search uses.
    hybrid_midstate_kernel<<<1, 1>>>(blocks);
    check(cudaGetLastError(), "hybrid_midstate_kernel");
    check(
        cudaMemcpyFromSymbol(hash.midstate, g_hybrid_midstate, sizeof(hash.midstate)),
        "cudaMemcpyFromSymbol hybrid midstate"
    );
    check(cudaMemcpyToSymbol(c_hybrid, &hash, sizeof(hash)), "cudaMemcpyToSymbol hybrid prefix");
}

}  // namespace
