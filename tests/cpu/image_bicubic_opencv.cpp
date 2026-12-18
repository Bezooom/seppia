#include "image/image.h"
#include "test_support.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace seppia;

double cubic_w_neg075(double x) noexcept {
    x = std::fabs(x);
    if (x < 1.0) return ((1.25 * x - 2.25) * x) * x + 1.0;
    if (x < 2.0) return ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0;
    return 0.0;
}

std::vector<float> ref_bicubic_opencv(const std::vector<uint8_t>& rgb, int src_h, int src_w,
                                      int dst_h, int dst_w) {
    std::vector<float> out(static_cast<std::size_t>(dst_h) * static_cast<std::size_t>(dst_w) * 3u);
    const double sy = static_cast<double>(src_h) / static_cast<double>(dst_h);
    const double sx = static_cast<double>(src_w) / static_cast<double>(dst_w);
    for (int dy = 0; dy < dst_h; ++dy) {
        const double fy = (dy + 0.5) * sy - 0.5;
        const int iy = static_cast<int>(std::floor(fy));
        double wy[4];
        double wy_sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            wy[k] = cubic_w_neg075(fy - (iy - 1 + k));
            wy_sum += wy[k];
        }
        for (int k = 0; k < 4; ++k) wy[k] /= wy_sum;

        for (int dx = 0; dx < dst_w; ++dx) {
            const double fx = (dx + 0.5) * sx - 0.5;
            const int ix = static_cast<int>(std::floor(fx));
            double wx[4];
            double wx_sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                wx[k] = cubic_w_neg075(fx - (ix - 1 + k));
                wx_sum += wx[k];
            }
            for (int k = 0; k < 4; ++k) wx[k] /= wx_sum;

            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int ky = 0; ky < 4; ++ky) {
                    const int sy_i = std::clamp(iy - 1 + ky, 0, src_h - 1);
                    double row = 0.0;
                    for (int kx = 0; kx < 4; ++kx) {
                        const int sx_i = std::clamp(ix - 1 + kx, 0, src_w - 1);
                        const std::size_t idx =
                            (static_cast<std::size_t>(sy_i) * src_w + sx_i) * 3u + c;
                        row += wx[kx] * (static_cast<double>(rgb[idx]) / 255.0);
                    }
                    acc += wy[ky] * row;
                }
                out[(static_cast<std::size_t>(dy) * dst_w + dx) * 3u + c] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

void test_bicubic_opencv_exactness() {
    const int src_h = 17;
    const int src_w = 23;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(src_h) * src_w * 3u);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }

    for (const auto& [dh, dw] : std::vector<std::pair<int, int>>{
             {17, 23}, {17, 46}, {34, 23}, {28, 28}, {14, 28}, {56, 42}}) {
        const std::vector<float> got = image::resize_bicubic_opencv(rgb, src_h, src_w, dh, dw);
        const std::vector<float> ref = ref_bicubic_opencv(rgb, src_h, src_w, dh, dw);
        SEPPIA_TEST_EQ(got.size(), ref.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            SEPPIA_TEST_NEAR(got[i], ref[i], 1e-4f);
        }
    }
}

void test_grid_spec_max_side_deferred() {
    image::GridSpec gs{};
    gs.tile_px = 28;
    gs.row_extra_tokens = 1;
    gs.max_side_px = 1540;
    gs.max_tokens = 3080;
    gs.resize_policy = image::ResizePolicy::max_side_deferred_f32;

    SEPPIA_TEST_EQ(gs.tokens(100, 200), 4 * (8 + 1));
    SEPPIA_TEST_EQ(gs.tokens(3080, 1540), 55 * (28 + 1));
    SEPPIA_TEST_EQ(gs.tokens(1540, 1540), 55 * (55 + 1));
    SEPPIA_TEST_EQ(image::round_half_even_pos(2.5), 2);
    SEPPIA_TEST_EQ(image::round_half_even_pos(3.5), 4);
    SEPPIA_TEST_EQ(image::round_half_even_pos(768.5), 768);
    SEPPIA_TEST_EQ(image::round_half_even_pos(769.5), 770);
}

}  // namespace

int main() {
    test_bicubic_opencv_exactness();
    test_grid_spec_max_side_deferred();
    return 0;
}
