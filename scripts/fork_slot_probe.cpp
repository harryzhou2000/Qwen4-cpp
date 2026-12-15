#include "tier/slab.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Order = std::array<int32_t, 8>;
constexpr Order k_pilot = {5, 6, 3, 1, 0, 4, 7, 2};
constexpr std::size_t k_mib = 1u << 20;

void sweep(std::size_t prime, std::size_t extended, std::size_t minimum) {
    using namespace seppia::tier;
    Slab initial(7168 * k_mib, Slab::k_default_align_bytes, minimum * k_mib);
    Order order = {0, 1, 2, 3, 4, 5, 6, 7};
    for (auto id : order) {
        if (!initial.alloc(Entry{{id}, {}, {}, false}, prime)) {
            throw std::runtime_error("prime allocation failed");
        }
    }
    std::array<int, 9> histogram{};
    int evictions = 0;
    std::string pilot;
    int pilot_evictions = 0;
    do {
        auto slab = initial;
        int32_t previous = -1;
        int count = 0;
        std::string hits;
        for (const auto client : order) {
            const std::array<int32_t, 2> request = {client, 99};
            const auto saved = slab.find_prefix(request, 1);
            if (previous >= 0) {
                std::vector<SlabEvicted> out;
                const auto parked = slab.alloc(Entry{{previous, 99}, {}, {}, false}, extended,
                                               &out, saved ? saved->id : 0);
                if (!parked || parked->meta->payload_bytes != extended) {
                    throw std::runtime_error("invalid extension");
                }
                for (const auto& e : out) count += !e.superseded;
            }
            if (saved) {
                const auto restored = slab.lookup(saved->id);
                if (!restored || restored->payload_bytes != prime) {
                    throw std::runtime_error("lost protected prefix");
                }
                slab.touch(saved->id);
            }
            hits += saved ? '1' : '0';
            previous = client;
        }
        if (order == k_pilot) {
            pilot = hits;
            pilot_evictions = count;
        }
        ++histogram[std::count(hits.begin(), hits.end(), '1')];
        evictions += count;
    } while (std::next_permutation(order.begin(), order.end()));
    const auto usage = initial.usage();
    std::cout << minimum << ',' << usage.slots_used << ',' << usage.used_bytes << ',' << pilot
              << ',' << pilot_evictions << ',' << evictions;
    for (auto count : histogram) std::cout << ',' << count;
    std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const auto prime = std::stoull(argv[1]);
    const auto extended = std::stoull(argv[2]);
    std::cout << "min_slot_mib,primed,used_bytes,pilot_hits,pilot_evictions,all_evictions";
    for (int i = 0; i <= 8; ++i) std::cout << ",orders_with_" << i << "_hits";
    std::cout << '\n';
    for (const auto mib : {0, 768, 800, 816, 817, 832, 896, 897}) sweep(prime, extended, mib);
}
