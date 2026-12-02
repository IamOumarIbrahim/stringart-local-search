// Count strings whose fine pixels inside the circle equal those of a lower tangent string of
// the same pin pair ("twins", never checked by the change-marks variant). Prints one JSON line.
//   twins <target 512 png>      (the target is only needed by init; the count does not use it)
#include "../src/core.h"

using namespace sx;

static bool same(int a, int b) {
    if (OFF[a + 1] - OFF[a] != OFF[b + 1] - OFF[b]) return false;
    for (uint32_t i = 0; i < OFF[a + 1] - OFF[a]; ++i)
        if (SB[OFF[a] + i] != SB[OFF[b] + i] || SM[OFF[a] + i] != SM[OFF[b] + i]) return false;
    return true;
}

int main(int argc, char** argv) {
    init(argv[1]);
    long twins = 0;
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j) {
            int b = BASE[i * P + j];
            for (int v = 1; v < 4; ++v)
                for (int u = 0; u < v; ++u)
                    if (same(b + u, b + v)) { ++twins; break; }
        }
    std::printf("{\"strings\": %d, \"twins\": %ld, \"distinct\": %ld}\n", NE, twins, NE - twins);
}
