#include "image/image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace seppia::image {
namespace {

struct TapSpan {
    int first = 0;
    int offset = 0;
    int count = 0;
};

struct TapTable {
    std::vector<TapSpan> spans;
    std::vector<float> weights;
};

TapTable build_taps(int in_px, int out_px) {
    TapTable table;
    table.spans.resize(std::size_t(out_px));
    table.weights.reserve(std::size_t(in_px) + std::size_t(out_px));
    const double step = double(in_px) / double(out_px);
    for (int o = 0; o < out_px; ++o) {
        const double lo = o * step;
        const double hi = (o + 1) * step;
        const int first = std::min(in_px - 1, int(std::floor(lo)));
        const int last = std::min(in_px - 1, std::max(first, int(std::ceil(hi)) - 1));
        const int offset = int(table.weights.size());
        const int count = last - first + 1;
        table.spans[std::size_t(o)] = TapSpan{first, offset, count};
        double sum = 0.0;
        for (int i = first; i <= last; ++i) {
            const double w = std::max(0.0, std::min(hi, double(i + 1)) - std::max(lo, double(i)));
            table.weights.push_back(float(w));
            sum += w;
        }
        for (int i = 0; i < count; ++i) {
            float& w = table.weights[std::size_t(offset + i)];
            w = float(double(w) / sum);
        }
    }
    return table;
}

}  // namespace

std::vector<std::uint8_t> reduce(std::span<const std::uint8_t> rgb, int height_px, int width_px, int out_height_px,
                                 int out_width_px) {
    if (height_px < 1 || width_px < 1 || out_height_px < 1 || out_width_px < 1 || out_height_px > height_px ||
        out_width_px > width_px || rgb.size() != std::size_t(height_px) * width_px * 3) {
        throw std::invalid_argument("image::reduce: bad sizes");
    }
    const TapTable tx = build_taps(width_px, out_width_px);
    const TapTable ty = build_taps(height_px, out_height_px);
    const TapSpan* x_spans = tx.spans.data();
    const float* x_weights = tx.weights.data();
    const TapSpan* y_spans = ty.spans.data();
    const float* y_weights = ty.weights.data();

    std::vector<float> rows(std::size_t(height_px) * out_width_px * 3);
    for (int y = 0; y < height_px; ++y) {
        const std::uint8_t* src = rgb.data() + std::size_t(y) * width_px * 3;
        float* dst = rows.data() + std::size_t(y) * out_width_px * 3;
        for (int x = 0; x < out_width_px; ++x, dst += 3) {
            const TapSpan& span = x_spans[x];
            const float* w = x_weights + span.offset;
            const std::uint8_t* p = src + std::size_t(span.first) * 3;
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            for (int i = 0; i < span.count; ++i, p += 3) {
                const float wi = w[i];
                r += wi * p[0];
                g += wi * p[1];
                b += wi * p[2];
            }
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
        }
    }

    const std::size_t row_elems = std::size_t(out_width_px) * 3;
    std::vector<std::uint8_t> out(std::size_t(out_height_px) * row_elems);
    std::vector<float> acc(row_elems);
    for (int y = 0; y < out_height_px; ++y) {
        const TapSpan& span = y_spans[y];
        const float* w = y_weights + span.offset;
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int i = 0; i < span.count; ++i) {
            const float wi = w[i];
            const float* src = rows.data() + (std::size_t(span.first) + std::size_t(i)) * row_elems;
            for (std::size_t j = 0; j < row_elems; ++j) acc[j] += wi * src[j];
        }
        std::uint8_t* dst = out.data() + std::size_t(y) * row_elems;
        for (std::size_t j = 0; j < row_elems; ++j) {
            dst[j] = std::uint8_t(std::clamp(std::lround(acc[j]), 0l, 255l));
        }
    }
    return out;
}

std::vector<float> resize_bicubic_opencv(std::span<const std::uint8_t> rgb, int height_px, int width_px,
                                         int out_height_px, int out_width_px) {
    if (height_px < 1 || width_px < 1 || out_height_px < 1 || out_width_px < 1 ||
        rgb.size() != std::size_t(height_px) * std::size_t(width_px) * 3u) {
        throw std::invalid_argument("image::resize_bicubic_opencv: bad sizes");
    }
    const std::size_t out_elems = std::size_t(out_height_px) * std::size_t(out_width_px) * 3u;
    std::vector<float> out(out_elems);
    if (height_px == out_height_px && width_px == out_width_px) {
        constexpr float k_inv_255 = 1.0f / 255.0f;
        for (std::size_t i = 0; i < out_elems; ++i) {
            out[i] = static_cast<float>(rgb[i]) * k_inv_255;
        }
        return out;
    }

    struct CubicFilter {
        int idx[4];
        float w[4];
    };
    const auto build_filters = [](int in_px, int out_px) {
        std::vector<CubicFilter> result(static_cast<std::size_t>(out_px));
        const double scale = static_cast<double>(in_px) / static_cast<double>(out_px);
        constexpr float k_a = -0.75f;
        for (int i = 0; i < out_px; ++i) {
            const float pos = static_cast<float>((static_cast<double>(i) + 0.5) * scale - 0.5);
            const int base = static_cast<int>(std::floor(pos));
            const float x = pos - static_cast<float>(base);
            const float y = 1.0f - x;
            CubicFilter& f = result[static_cast<std::size_t>(i)];
            for (int j = 0; j < 4; ++j) {
                f.idx[j] = std::clamp(base + j - 1, 0, in_px - 1);
            }
            f.w[0] = k_a * x * y * y;
            f.w[1] = ((k_a + 2.0f) * x - (k_a + 3.0f)) * x * x + 1.0f;
            f.w[2] = ((k_a + 2.0f) * y - (k_a + 3.0f)) * y * y + 1.0f;
            f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
        }
        return result;
    };

    const std::vector<CubicFilter> cols = build_filters(width_px, out_width_px);
    const std::vector<CubicFilter> rows = build_filters(height_px, out_height_px);
    constexpr float k_inv_255 = 1.0f / 255.0f;
    std::size_t dst_off = 0;
    for (const CubicFilter& row : rows) {
        for (const CubicFilter& col : cols) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; ++j) {
                const std::size_t row_off = std::size_t(row.idx[j]) * std::size_t(width_px) * 3u;
                for (int i = 0; i < 4; ++i) {
                    const std::uint8_t* p = rgb.data() + row_off + std::size_t(col.idx[i]) * 3u;
                    const float w = col.w[i] * row.w[j];
                    acc[0] += static_cast<float>(p[0]) * w;
                    acc[1] += static_cast<float>(p[1]) * w;
                    acc[2] += static_cast<float>(p[2]) * w;
                }
            }
            out[dst_off++] = acc[0] * k_inv_255;
            out[dst_off++] = acc[1] * k_inv_255;
            out[dst_off++] = acc[2] * k_inv_255;
        }
    }
    return out;
}

}  // namespace seppia::image
