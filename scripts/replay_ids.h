// Instrumentation for isolated profiling binaries. Never link this into a serving build.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

struct ReplayIds {
    std::vector<int32_t> ids;
    std::vector<int32_t> produced;
    int rounds = 0, verified = 0, lookups = 0, trees = 0;
    bool active = false;
#ifdef SEPPIA_TREE_RECORD_INPUTS
    std::ofstream tree_log;
    void record_tree(int pos, const int32_t* tokens, const uint32_t* paths,
                     const int32_t* targets, bool carry) {
        if (!tree_log.is_open()) tree_log.open(REPLAY_ROOT "narrow.txt", std::ios::trunc);
        tree_log << pos;
        for (int i = 0; i < 8; ++i) tree_log << ' ' << tokens[i];
        for (int i = 0; i < 8; ++i)
            tree_log << ' ' << (paths[i] | ((i == 0 && carry) ? 0x80000000u : 0u));
        for (int i = 0; i < 8; ++i) tree_log << ' ' << targets[i];
        tree_log << '\n';
        if (!tree_log) std::abort();
    }
#endif

    ReplayIds(int limit, int vocab) {
        std::ifstream file(REPLAY_ROOT "request.txt");
        std::string mode;
        int n = 0;
        if (!(file >> mode)) std::abort();
        if (mode == "idle") return;
        active = true;
        if (!(file >> n) || n != limit || n < 2 || n > 16384) std::abort();
        if (mode == "replay") {
            ids.resize(static_cast<size_t>(n));
            for (auto& token : ids) {
                if (!(file >> token) || token < 0 || token >= vocab) std::abort();
            }
        } else if (mode != "record") {
            std::abort();
        }
        produced.reserve(static_cast<size_t>(n));
    }

    int32_t choose(size_t index, int64_t natural) const {
        return ids.empty() ? static_cast<int32_t>(natural) : ids.at(index);
    }

    void count(int width, bool lookup = false, bool tree = false) {
        ++rounds;
        verified += width;
        lookups += static_cast<int>(lookup);
        trees += static_cast<int>(tree);
    }

    void save() const {
        if (!active) return;
        if (!ids.empty() && ids != produced) std::abort();
        std::ofstream file(REPLAY_ROOT "emitted.txt", std::ios::trunc);
        file << rounds << ' ' << verified << ' ' << lookups << ' ' << trees << '\n';
        for (auto t : produced) file << t << ' ';
        file.close();
        if (!file) std::abort();
    }
};
