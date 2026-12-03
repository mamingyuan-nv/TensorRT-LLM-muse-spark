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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

std::vector<Slot> allocateSlots(SlotAllocator& allocator, std::size_t count)
{
    std::vector<Slot> slots;
    slots.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        slots.push_back(allocator.allocate());
    }
    return slots;
}

// Release slots[first, last). Slot's implicit move leaves the source's slot id
// intact (std::optional<SlotId> is trivially copyable), so hand ownership over
// with setSlot(), which resets the source and makes double release impossible.
void releaseSlots(
    SlotAllocator& allocator, std::vector<Slot>& slots, std::size_t first = 0, std::size_t last = SIZE_MAX)
{
    for (std::size_t i = first; i < std::min(last, slots.size()); ++i)
    {
        Slot slot;
        slot.setSlot(slots[i]);
        allocator.release(std::move(slot));
    }
}

// Pool rebalance shrinks a pool group whose new size is still above the slot-ID
// high-water mark. Regression for NVBug 6225866: finishShrink() used to compute
// the expected overflow count as numActiveSlots - targetCapacity, which goes
// negative here, so the count never matched and the shrink threw instead of
// completing. Mirrors TestSlotAllocatorShrink.test_shrink_underused_pool in
// tests/unittest/kv_cache_manager_v2_tests/test_kv_cache_manager_v2.py, which
// only covers the Python SlotAllocator.
TEST(KvCacheManagerV2SlotAllocatorTest, ShrinkUnderusedPool)
{
    SlotAllocator allocator{SlotCount{184064}};
    auto slots = allocateSlots(allocator, 2048);
    releaseSlots(allocator, slots);
    EXPECT_EQ(allocator.numActiveSlots(), 2048);

    allocator.prepareForShrink(SlotCount{122624});
    EXPECT_EQ(allocator.numOverflowSlots(), 0);

    EXPECT_TRUE(allocator.finishShrink());
    EXPECT_EQ(allocator.numSlots(), 122624);
    EXPECT_EQ(allocator.numActiveSlots(), 2048);
    EXPECT_FALSE(allocator.shrinkInProgress());
}

// The non-trivial migration path: every ID is issued, half are released, and the
// pool shrinks to half. The released overflow-range slots must be reclaimed by
// finishShrink(). Mirrors test_shrink_touched_pool.
TEST(KvCacheManagerV2SlotAllocatorTest, ShrinkTouchedPool)
{
    SlotAllocator allocator{SlotCount{16}};
    auto slots = allocateSlots(allocator, 16);
    releaseSlots(allocator, slots, 8);
    EXPECT_EQ(allocator.numActiveSlots(), 16);

    allocator.prepareForShrink(SlotCount{8});
    EXPECT_EQ(allocator.numOverflowSlots(), 8);

    EXPECT_TRUE(allocator.finishShrink());
    EXPECT_EQ(allocator.numSlots(), 8);
    EXPECT_EQ(allocator.numActiveSlots(), 8);
    EXPECT_FALSE(allocator.shrinkInProgress());

    // Leave the allocator quiescent so the debug-build destructor checks pass.
    releaseSlots(allocator, slots, 0, 8);
}

// SlotId is signed, so an upper-bound-only test admits negative ids, which convert to a huge
// size_t and index far outside the pool.
TEST(KvCacheManagerV2SlotAllocatorTest, RejectsSlotIdsOutsideThePool)
{
    SlotAllocator allocator{SlotCount{8}};

    EXPECT_FALSE(allocator.isValidSlotId(SlotId{-1}));
    EXPECT_FALSE(allocator.isValidSlotId(SlotId{std::numeric_limits<SlotCount>::min()}));
    EXPECT_TRUE(allocator.isValidSlotId(SlotId{0}));
    EXPECT_TRUE(allocator.isValidSlotId(SlotId{7}));
    EXPECT_FALSE(allocator.isValidSlotId(SlotId{8}));
}

// TLLM_KV_CACHE_MANAGER_V2_DETERMINISTIC_SLOTS (read once per process): run this binary with it unset and with
// it set to 1. Unset, takeFreeSlot() keeps its rule: a recycled slot whose event is done before a never-used id,
// else a never-used id, else the front of the recycled queue. Set, it never looks at readiness: a never-used id
// first, then the front of the recycled queue. Either way, once every id is in use the recycled queue is first in,
// first out. (A slot released without an event is ready at once.)
TEST(KvCacheManagerV2SlotAllocatorTest, FreeSlotOrderFollowsTheDeterministicSwitch)
{
    char const* env = std::getenv("TLLM_KV_CACHE_MANAGER_V2_DETERMINISTIC_SLOTS");
    bool const deterministic = env != nullptr && std::strcmp(env, "1") == 0;
    SlotAllocator allocator{SlotCount{6}};
    auto slots = allocateSlots(allocator, 4);
    for (std::size_t i = 0; i < slots.size(); ++i)
    {
        EXPECT_EQ(toSizeT(slots[i].slotId()), i);
    }
    releaseSlots(allocator, slots, 1, 2);
    Slot next = allocator.allocate();
    EXPECT_EQ(toSizeT(next.slotId()), deterministic ? std::size_t{4} : std::size_t{1});
    slots[1].setSlot(next);
    auto rest = allocateSlots(allocator, 2);  // the remaining ids: 5 and 1 (deterministic) or 4 and 5 (default)
    EXPECT_EQ(toSizeT(rest[0].slotId()), deterministic ? std::size_t{5} : std::size_t{4});
    EXPECT_EQ(toSizeT(rest[1].slotId()), deterministic ? std::size_t{1} : std::size_t{5});
    EXPECT_EQ(allocator.numFreeSlots(), SlotCount{0});
    // every id in use: releases come back first in, first out in both rules
    releaseSlots(allocator, slots, 2, 3);
    releaseSlots(allocator, slots, 0, 1);
    auto again = allocateSlots(allocator, 2);
    EXPECT_EQ(toSizeT(again[0].slotId()), std::size_t{2});
    EXPECT_EQ(toSizeT(again[1].slotId()), std::size_t{0});
    releaseSlots(allocator, again);
    releaseSlots(allocator, rest);
    releaseSlots(allocator, slots, 1, 2);
    releaseSlots(allocator, slots, 3, 4);
}

} // namespace
