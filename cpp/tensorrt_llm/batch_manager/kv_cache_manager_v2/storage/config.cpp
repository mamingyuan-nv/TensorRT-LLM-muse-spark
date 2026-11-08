/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kv_cache_manager_v2/storage/config.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/utils/math.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// StorageConfig methods
// ---------------------------------------------------------------------------

LifeCycleId StorageConfig::numLifeCycles() const
{
    LifeCycleId count{0};
    for (auto const& sd : slotDescList)
    {
        count += static_cast<int>(sd.variants.size());
    }
    return count;
}

TypedVec<LifeCycleId, PoolGroupIndex> StorageConfig::lifeCycleGrouping() const
{
    LifeCycleId n = numLifeCycles();
    TypedVec<LifeCycleId, PoolGroupIndex> ret(n, PoolGroupIndex{-1});
    for (PoolGroupIndex poolGroupIndex{0}; poolGroupIndex < slotDescList.size(); ++poolGroupIndex)
    {
        for (auto const& variant : slotDescList[poolGroupIndex].variants)
        {
            ret[variant.lifeCycleId] = poolGroupIndex;
        }
    }
    return ret;
}

std::map<BufferId, BufferAttr> StorageConfig::bufferAttributes() const
{
    std::map<BufferId, BufferAttr> ret;
    for (auto const& sd : slotDescList)
    {
        for (auto const& variant : sd.variants)
        {
            LifeCycleId lcId = variant.lifeCycleId;
            for (PoolIndex poolIndex{0}; poolIndex < variant.coalescedBuffers.size(); ++poolIndex)
            {
                auto const& cb = variant.coalescedBuffers[poolIndex];
                size_t offset = 0;
                for (auto const& bufId : cb.bufferIds)
                {
                    int exp = 1;
                    auto it = expansion.find(bufId);
                    if (it != expansion.end())
                        exp = it->second;

                    ret[bufId] = BufferAttr{lcId, poolIndex, offset, cb.singleBufferSize, exp};
                    offset += cb.singleBufferSize;
                }
            }
        }
    }
    return ret;
}

std::unordered_map<LayerId, LifeCycleId> StorageConfig::layerToLifeCycleIds() const
{
    std::unordered_map<LayerId, LifeCycleId> map;
    for (auto const& [bufId, attr] : bufferAttributes())
    {
        auto [it, inserted] = map.emplace(bufId.layerId, attr.lifeCycleId);
        if (!inserted)
        {
            TLLM_CHECK_DEBUG(it->second == attr.lifeCycleId);
        }
    }
    return map;
}

std::map<LayerId, LayerAttr> StorageConfig::layerAttributes() const
{
    std::map<LayerId, LayerAttr> ret;
    for (auto const& pg : slotDescList)
    {
        for (auto const& variant : pg.variants)
        {
            LifeCycleId lcId = variant.lifeCycleId;
            for (PoolIndex poolIndex{0}; poolIndex < variant.coalescedBuffers.size(); ++poolIndex)
            {
                auto const& cb = variant.coalescedBuffers[poolIndex];
                // Count how many buffers per layer in this coalesced buffer.
                std::unordered_map<LayerId, int> slotUtilPerLayer;
                for (auto const& bufId : cb.bufferIds)
                {
                    slotUtilPerLayer[bufId.layerId] += 1;
                }
                int buffersPerSlot = cb.numBuffers();

                for (auto const& [layerId, count] : slotUtilPerLayer)
                {
                    auto it = ret.find(layerId);
                    if (it == ret.end())
                    {
                        LayerAttr attr;
                        attr.lifeCycleId = lcId;
                        attr.slotUtil.resize(variant.coalescedBuffers.size(), 0);
                        attr.slotUtilFracMax = Rational{0, 1};
                        it = ret.emplace(layerId, std::move(attr)).first;
                    }
                    auto& attr = it->second;
                    TLLM_CHECK_DEBUG(attr.lifeCycleId == lcId);
                    attr.slotUtil[poolIndex] = count;
                    Rational frac{count, buffersPerSlot};
                    if (frac > attr.slotUtilFracMax)
                    {
                        attr.slotUtilFracMax = frac;
                    }
                }
            }
        }
    }
    return ret;
}

// ---------------------------------------------------------------------------
// [overlay dep8:TRTLLM_KVCM2_KV_GROUP] Opt-in K/V slot order (declared engine edit E1, Muse Spark DEP8 study).
//
// Unset, empty or "0" (default): createStorageConfig is unchanged. Set to an integer G >= 2: every coalesced buffer
// whose buffer ids are exactly per-layer (key, value) pairs [K(l0) V(l0) K(l1) V(l1) ...] and whose layer count is a
// multiple of G is reordered to [K(l0..l{G-1}) V(l0..l{G-1}) K(lG..l{2G-1}) V(lG..l{2G-1}) ...], so that
// V(l) = K(l) + G buffers inside the slot (G = 4 with 32 KiB pages puts V at K + 128 KiB, address bit 17).
// Everything in this manager derives buffer offsets from bufferIds order (bufferAttributes(): base addresses,
// page-index converters, page strides, aggregated pages), so nothing else here changes. Consumers outside the
// manager that assume V(l) = K(l) + 1 buffer must opt in separately (the attention op takes an explicit K page
// offset from a third host_kv_cache_pool_mapping column, E2). The variable is read on every call, i.e. once per
// KvCacheManager construction, so a caller can scope it to one manager.
// ---------------------------------------------------------------------------
namespace
{

int overlayKvGroupLayersFromEnv()
{
    char const* env = std::getenv("TRTLLM_KVCM2_KV_GROUP");
    if (env == nullptr || env[0] == '\0' || (env[0] == '0' && env[1] == '\0'))
    {
        return 0;
    }
    char* end = nullptr;
    long const value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value < 2 || value > 4096)
    {
        TLLM_LOG_WARNING("[overlay dep8:TRTLLM_KVCM2_KV_GROUP] ignoring invalid value '%s' (want an integer >= 2)", env);
        return 0;
    }
    return static_cast<int>(value);
}

void overlayKvGroupReorder(CoalescedBuffer& cb, int groupLayers, LifeCycleId lcId)
{
    auto& ids = cb.bufferIds;
    size_t const n = ids.size();
    size_t const g = static_cast<size_t>(groupLayers);
    size_t const numLayers = n / 2;
    bool eligible = n > 0 && n % 2 == 0 && numLayers % g == 0;
    for (size_t i = 0; eligible && i < numLayers; ++i)
    {
        BufferId const& k = ids[2 * i];
        BufferId const& v = ids[2 * i + 1];
        eligible = k.role == "key" && v.role == "value" && k.layerId == v.layerId;
    }
    if (eligible)
    {
        std::vector<BufferId> out;
        out.reserve(n);
        for (size_t first = 0; first < numLayers; first += g)
        {
            for (size_t j = 0; j < g; ++j)
            {
                out.push_back(ids[2 * (first + j)]);
            }
            for (size_t j = 0; j < g; ++j)
            {
                out.push_back(ids[2 * (first + j) + 1]);
            }
        }
        ids = std::move(out);
    }
    TLLM_LOG_INFO("[overlay dep8:TRTLLM_KVCM2_KV_GROUP] life cycle %d: %zu buffers of %zu B %s (G=%d)",
        static_cast<int>(lcId.value()), n, cb.singleBufferSize,
        eligible ? "reordered to K/V groups" : "kept in pristine order (not per-layer key/value pairs, or layers % G != 0)",
        groupLayers);
}

} // namespace

// ---------------------------------------------------------------------------
// createStorageConfig — factory function.
// Mirrors _storage/_config.py::create_storage_config.
// ---------------------------------------------------------------------------
StorageConfig createStorageConfig(KVCacheManagerConfig const& config)
{
    LifeCycleRegistry registry{config};
    int tokensPerBlock = config.tokensPerBlock;
    int const overlayKvGroup = overlayKvGroupLayersFromEnv(); // [overlay dep8:TRTLLM_KVCM2_KV_GROUP] 0 = off

    // Map: lifeCycleId → (bufferSize → list of BufferId).
    // Outer map key is LifeCycleId; inner map key is expanded buffer size.
    // NOTE: Python uses insertion-ordered dict/defaultdict here. The std::map
    // grouping below intentionally remains sorted, which can make observable
    // pool-group indices/layout order differ from Python. Later lookups use
    // StorageConfig mappings, so this is not expected to affect correctness.
    std::map<LifeCycleId, std::map<size_t, std::vector<BufferId>>> bufferGroups;
    std::unordered_map<BufferId, int, BufferIdHash> expansionMap;

    for (auto const& layer : config.layers)
    {
        LifeCycle lc = makeLifeCycle(layer, tokensPerBlock);
        LifeCycleId lcId = registry.getId(lc);

        std::visit(
            [&](auto const& cfg)
            {
                for (auto const& buf : cfg.buffers)
                {
                    int tpbo = buf.tokensPerBlockOverride.value_or(tokensPerBlock);
                    int exp = exactDiv(tokensPerBlock, tpbo);
                    size_t expandedSize = buf.size * static_cast<size_t>(exp);

                    BufferId bid{cfg.layerId, buf.role};
                    expansionMap[bid] = exp;
                    bufferGroups[lcId][expandedSize].push_back(bid);
                }
            },
            layer);
    }

    // Build one SlotDescVariant per life cycle.
    // Each variant: coalesced buffers sorted by size descending.
    std::vector<SlotDescVariant> slotGroups;
    slotGroups.reserve(bufferGroups.size());
    for (auto const& [lcId, sizeMap] : bufferGroups)
    {
        SlotDescVariant var;
        var.lifeCycleId = lcId;
        for (auto const& [sz, bufIds] : sizeMap)
        {
            CoalescedBuffer cb;
            cb.singleBufferSize = sz;
            cb.bufferIds = bufIds;
            if (overlayKvGroup > 0)
            {
                overlayKvGroupReorder(cb, overlayKvGroup, lcId); // [overlay dep8:TRTLLM_KVCM2_KV_GROUP]
            }
            var.coalescedBuffers.push_back(std::move(cb));
        }
        // Sort descending by size.
        std::sort(var.coalescedBuffers.begin(), var.coalescedBuffers.end(),
            [](CoalescedBuffer const& a, CoalescedBuffer const& b) { return a.size() > b.size(); });
        slotGroups.push_back(std::move(var));
    }

    // Keep sparse and dense lifecycles in separate GPU pools even when slot sizes match.
    struct PoolGroupKey
    {
        std::vector<size_t> slotSizes;
        bool isSparse = false;

        bool operator<(PoolGroupKey const& other) const
        {
            return std::tie(slotSizes, isSparse) < std::tie(other.slotSizes, other.isSparse);
        }
    };

    std::map<PoolGroupKey, std::vector<SlotDescVariant>> poolGroups;
    for (auto& sg : slotGroups)
    {
        auto const sizes = sg.slotSizeList();
        auto const* attn = std::get_if<AttnLifeCycle>(&registry.getLifeCycle(sg.lifeCycleId));
        bool const isSparse = attn != nullptr && attn->isSparse;
        poolGroups[{.slotSizes = sizes.raw(), .isSparse = isSparse}].push_back(std::move(sg));
    }

    StorageConfig out;
    out.cacheTiers = TypedVec<CacheLevel, CacheTierConfig>{config.cacheTiers};
    out.expansion = expansionMap;

    for (auto& [key, variants] : poolGroups)
    {
        SlotDesc sd;
        sd.variants = std::move(variants);
        out.slotDescList.push_back(std::move(sd));
    }

    // A21: Assert all life_cycle_ids across all SlotDescVariants are unique.
    // Mirrors Python StorageConfig.__post_init__:
    //   all_life_cycle_ids = [lc_id for variant in self.slot_desc_list for lc_id in variant.life_cycle_ids]
    //   assert len(all_life_cycle_ids) == len(set(all_life_cycle_ids))
    if (TLLM_UNLIKELY(gDebug))
    {
        std::unordered_set<LifeCycleId> allLcIds;
        for (auto const& sd : out.slotDescList)
        {
            for (auto const& variant : sd.variants)
            {
                [[maybe_unused]] bool inserted = allLcIds.insert(variant.lifeCycleId).second;
                TLLM_CHECK_WITH_INFO(inserted, "Duplicate life_cycle_id across SlotDescVariants");
            }
        }
    }

    return out;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
