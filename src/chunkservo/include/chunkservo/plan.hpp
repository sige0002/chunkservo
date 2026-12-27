// SPDX-License-Identifier: MIT
// Standalone C++17 reader for a published chunkservo.Plan. No dynamic storage.
// A writer must finish assign() before handing the instance to a reader.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace chunkservo {

template <std::size_t Axes>
struct Reference {
    std::array<double, Axes> q{}, v{}, a{}, jerk{};
    bool holding{};
};

template <std::size_t Axes, std::size_t MaxSpans = 256>
class Plan {
    static_assert(Axes > 0 && MaxSpans > 0);
    static constexpr std::size_t capacity = (MaxSpans + 3) * Axes;
    std::array<double, capacity> p_{};
    std::size_t count_{};
    double origin_{}, dt_{};
    std::int64_t first_{};

    double knot(double k) const noexcept { return origin_ + k / (1.0 / dt_); }

public:
    // Source is a trusted, published Python Plan. count is the total number
    // of doubles in its row-major controls. Basic integrity checks here do
    // not rerun the planner's limits, timestamp or continuity checks.
    [[nodiscard]] bool assign(double origin, double knot_dt, std::int64_t first,
                              const double* src, std::size_t count) noexcept {
        if (!src || count < 3 * Axes || count > capacity || count % Axes ||
            !std::isfinite(origin) || !(1e-6 <= knot_dt && knot_dt <= 60.) ||
            first < 0 || first > (std::int64_t{1} << 42))
            return false;
        for (std::size_t i = 0; i < count; ++i)
            if (!std::isfinite(src[i]) ||
                (i >= count - 2 * Axes && src[i] != src[i - Axes]))
                return false;
        std::copy_n(src, count, p_.data());
        count_ = count;
        first_ = first;
        dt_ = knot_dt;
        origin_ = origin;
        return true;
    }

    [[nodiscard]] bool sample(double t, Reference<Axes>& r) const noexcept {
        if (!count_ || !std::isfinite(t) || t < knot(first_))
            return false;
        auto spans = count_ / Axes - 3;
        r.holding = t >= knot(first_ + spans);
        if (r.holding) {
            std::copy_n(p_.data() + count_ - Axes, Axes, r.q.begin());
            r.v.fill(0.);
            r.a.fill(0.);
            r.jerk.fill(0.);
            return true;
        }
        double z = (t - origin_) / dt_;
        double nearest = std::round(z);
        if (t == knot(nearest)) z = nearest;
        z -= first_;
        auto i = std::min(static_cast<std::size_t>(std::max(0., z)), spans - 1);
        const double u = std::clamp(z - i, 0., 1.);
        const double* p = p_.data() + i * Axes;
        const double h2 = dt_ * dt_;
        for (std::size_t k = 0; k < Axes; ++k) {
            double d = p[k + Axes] - p[k];
            double e = p[k + 2 * Axes] - p[k + Axes];
            double f = p[k + 3 * Axes] - p[k + 2 * Axes];
            double dd = e - d;
            double j = (f - e) - dd;
            r.q[k] = p[k + Axes] + dd / 6. +
                u * (.5 * (d + e) + u * (.5 * dd + u * j / 6.));
            r.v[k] = (.5 * (d + e) + u * (dd + .5 * u * j)) / dt_;
            r.a[k] = (dd + u * j) / h2;
            r.jerk[k] = j / (h2 * dt_);
        }
        return true;
    }
};

}  // namespace chunkservo
