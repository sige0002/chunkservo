// Read a two-axis test plan and sample times from stdin. See examples/native.py.
#include <chunkservo/plan.hpp>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    double origin, dt;
    std::int64_t first;
    std::size_t count;
    if (!(std::cin >> origin >> dt >> first >> count) || count > 518) return 1;
    std::vector<double> controls(count);
    for (auto& x : controls)
        if (!(std::cin >> x)) return 1;
    chunkservo::Plan<2> plan;
    if (!plan.assign(origin, dt, first, controls.data(), count)) return 1;

    // Only sample() belongs on a timing-sensitive thread. Stream I/O here is
    // for the example. Install a complete snapshot before its splice time.
    chunkservo::Reference<2> r;
    std::cout << std::setprecision(17);
    for (double t; std::cin >> t;) {
        if (!plan.sample(t, r)) return 2;
        for (const auto& field : {r.q, r.v, r.a, r.jerk})
            for (double x : field) std::cout << x << " ";
        std::cout << r.holding << "\n";
    }
}
