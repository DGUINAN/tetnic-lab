// LAB (claude/numa-split-1222): VELTRA_NUMA_SPLIT, for boxes where the pinned cores sit on two memory nodes (e.g. the two
// Cluster-on-Die halves of one Haswell-EP socket). Off by default; nothing changes without the variable.
//   VELTRA_NUMA_SPLIT=1      placement + two-ended task claiming
//   VELTRA_NUMA_SPLIT=copy   placement only (weights copied, first half of every tensor on node A, second half on node B)
//   VELTRA_NUMA_SPLIT=claim  two-ended claiming + task order only (no copy)
// Node A = node of the first CPU of VELTRA_PIN, node B = the first other node in that list.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif
#include "lb_common.h"

namespace lb {

inline int numa_cpu_node(int cpu) {
#ifndef _WIN32
    char p[96];
    for (int d = 0; d < 256; d++) {
        std::snprintf(p, sizeof p, "/sys/devices/system/node/node%d/cpu%d", d, cpu);
        if (access(p, F_OK) == 0) return d;
    }
#endif
    (void)cpu;
    return -1;
}

struct NumaSplit {
    bool place = false, claim = false;
    int cpuA = -1, cpuB = -1, nodeA = -1, nodeB = -1;
    std::vector<int> pin;   // the VELTRA_PIN list
    // side of pool thread i (0 = node A, 1 = anything else)
    int side(int i) const { return pin.empty() ? 0 : (numa_cpu_node(pin[(size_t)i % pin.size()]) == nodeA ? 0 : 1); }
};

inline const NumaSplit& numa_split() {
    static const NumaSplit s = [] {
        NumaSplit r;
        const char* e = lb::env_get("NUMA_SPLIT");
        if (!e || !e[0] || e[0] == '0') return r;
        const std::string mode(e);
        const char* pe = lb::env_get("PIN");
        if (!pe) { std::fprintf(stderr, "[numa-split] needs VELTRA_PIN with CPUs of two nodes; off\n"); return r; }
        const std::string t(pe);
        size_t p = 0;
        while (p < t.size()) {
            size_t q = t.find(',', p);
            if (q == std::string::npos) q = t.size();
            if (q > p) {
                const std::string tok = t.substr(p, q - p);
                const size_t dash = tok.find('-', 1);
                const int lo = std::atoi(tok.c_str());
                const int hi = dash == std::string::npos ? lo : std::atoi(tok.c_str() + dash + 1);
                for (int c = lo; c <= hi && c < lo + 4096; c++) r.pin.push_back(c);
            }
            p = q + 1;
        }
        if (r.pin.empty()) return r;
        r.cpuA = r.pin[0]; r.nodeA = numa_cpu_node(r.cpuA);
        for (int c : r.pin) { const int n = numa_cpu_node(c); if (n >= 0 && n != r.nodeA) { r.cpuB = c; r.nodeB = n; break; } }
        if (r.nodeA < 0 || r.nodeB < 0) { std::fprintf(stderr, "[numa-split] VELTRA_PIN covers one memory node only; off\n"); r.pin.clear(); return r; }
        r.place = mode == "1" || mode == "copy";
        r.claim = mode == "1" || mode == "claim";
        std::fprintf(stderr, "[numa-split] place=%d claim=%d node A=%d (cpu %d) node B=%d (cpu %d)\n", r.place, r.claim, r.nodeA, r.cpuA, r.nodeB, r.cpuB);
        return r;
    }();
    return s;
}

}  // namespace lb
