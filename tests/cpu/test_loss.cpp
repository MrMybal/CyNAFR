// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Finite-difference checks of the L1 + velocity loss, alone and end to end through the CyNNL MLP.

#include <doctest/doctest.h>

#include "cynafr/core/model.hpp"
#include "cynafr/train/loss.hpp"

#include "cynnl/core/mlp.hpp"

#include <cmath>
#include <vector>

using namespace cynafr;

namespace {

// Loss evaluated in double precision (reference for the finite differences).
double lossD(const std::vector<double>& p, const std::vector<float>& g, uint32_t W, uint32_t T, uint32_t D,
             const VelocityLossConfig& c) {
    const double n = static_cast<double>(W) * T * D;
    const double pairs = static_cast<double>(W) * (T - 1) * D;
    double l1 = 0.0, vel = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        l1 += std::abs(p[i] - g[i]);
    }
    for (uint32_t w = 0; w < W; ++w) {
        for (uint32_t t = 1; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                const size_t cur = (static_cast<size_t>(w) * T + t) * D + d, prev = cur - D;
                const double r = (p[cur] - p[prev]) - (g[cur] - g[prev]);
                vel += r * r;
            }
        }
    }
    return c.l1Weight * l1 / n + c.velocityWeight * vel / pairs;
}

} // namespace

TEST_CASE("L1 + velocity loss: analytic gradient == central finite differences") {
    const uint32_t W = 3, T = 6, D = 5;
    VelocityLossConfig cfg{1.0f, 3.0f};
    cynnl::Rng rng(21);
    std::vector<float> pred(W * T * D), tgt(pred.size()), grad(pred.size());
    for (size_t i = 0; i < pred.size(); ++i) {
        tgt[i] = rng.nextUniform01();
        // Keep |pred - target| away from the L1 kink so the central difference is exact.
        float p;
        do {
            p = rng.nextUniform01();
        } while (std::abs(p - tgt[i]) < 0.02f);
        pred[i] = p;
    }
    const float loss = l1VelocityLoss(pred, tgt, grad, W, T, D, cfg);
    std::vector<double> pd(pred.begin(), pred.end());
    CHECK(loss == doctest::Approx(lossD(pd, tgt, W, T, D, cfg)).epsilon(1e-5));
    const double eps = 1e-4;
    double maxErr = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        auto plus = pd, minus = pd;
        plus[i] += eps;
        minus[i] -= eps;
        const double num = (lossD(plus, tgt, W, T, D, cfg) - lossD(minus, tgt, W, T, D, cfg)) / (2.0 * eps);
        maxErr = std::max(maxErr, std::abs(num - grad[i]) / std::max(1e-3, std::abs(num)));
    }
    MESSAGE("loss gradient max relative error: " << maxErr);
    CHECK(maxErr < 1e-3);
    // Velocity term alone: a prediction with the exact target motion plus a constant offset
    // has zero velocity loss.
    std::vector<float> shifted(tgt.size());
    for (size_t i = 0; i < tgt.size(); ++i) {
        shifted[i] = tgt[i] + 0.1f;
    }
    VelocityLossConfig velOnly{0.0f, 1.0f};
    CHECK(l1VelocityLoss(shifted, tgt, {}, W, T, D, velOnly) == doctest::Approx(0.0f).epsilon(1e-6));
    CHECK(std::isnan(l1VelocityLoss(std::span<const float>(pred.data(), 3), tgt, {}, W, T, D, cfg)));
}

TEST_CASE("L1 + velocity loss: end-to-end finite differences through the CyNNL MLP weights") {
    auto net = cynnl::CpuNetwork::create(makeNetworkConfig(AfrPreset::Tiny, 5)).value();
    const cynnl::CpuMlp& mlp = net.mlp();
    const uint32_t W = 2, T = 4, N = W * T, D = kNetworkOutputDim;
    std::vector<float> params(net.mlpMasterParams().begin(), net.mlpMasterParams().end());
    cynnl::Rng rng(77);
    std::vector<float> in(static_cast<size_t>(N) * kNetworkInputDim), tgt(static_cast<size_t>(N) * D);
    for (float& v : in) {
        v = rng.nextUniform(-1.5f, 1.5f);
    }
    for (float& v : tgt) {
        v = rng.nextUniform01();
    }
    VelocityLossConfig cfg{1.0f, 4.0f};
    std::vector<float> out(tgt.size()), dOut(tgt.size()), dParams(params.size(), 0.0f);
    cynnl::MlpForwardCache cache;
    mlp.forwardTrain(in, params, out, cache, N);
    l1VelocityLoss(out, tgt, dOut, W, T, D, cfg);
    mlp.backward(in, params, cache, dOut, dParams, {});

    auto lossAt = [&](const std::vector<float>& p) {
        std::vector<float> o(tgt.size());
        mlp.forward(in, p, o, N);
        std::vector<double> od(o.begin(), o.end());
        return lossD(od, tgt, W, T, D, cfg);
    };
    const float eps = 2e-3f;
    uint32_t checked = 0, failed = 0;
    double worst = 0.0;
    for (int k = 0; k < 96; ++k) {
        const size_t i = rng.nextU32() % params.size();
        auto plus = params, minus = params;
        plus[i] += eps;
        minus[i] -= eps;
        const double num = (lossAt(plus) - lossAt(minus)) / (2.0 * eps);
        const double ana = dParams[i];
        const double err = std::abs(num - ana);
        const double tol = 2e-4 + 5e-2 * std::max(std::abs(num), std::abs(ana));
        ++checked;
        worst = std::max(worst, err);
        if (err > tol) {
            ++failed; // an L1 kink or a ReLU switch inside [w - eps, w + eps]
        }
    }
    MESSAGE("end-to-end gradient check: " << checked - failed << "/" << checked << " within tolerance, worst abs error "
                                          << worst);
    CHECK(failed <= checked / 16u);
}

TEST_CASE("Split backward: trainStepFromOutputGrad with the L1 + velocity gradient decreases the loss") {
    auto net = cynnl::CpuNetwork::create(makeNetworkConfig(AfrPreset::Tiny, 9, 5e-3f)).value();
    const uint32_t W = 4, T = 8, N = W * T, D = kNetworkOutputDim;
    cynnl::Rng rng(31);
    std::vector<float> in(static_cast<size_t>(N) * kNetworkInputDim), tgt(static_cast<size_t>(N) * D);
    for (float& v : in) {
        v = rng.nextUniform(-1.0f, 1.0f);
    }
    for (uint32_t s = 0; s < N; ++s) {
        for (uint32_t d = 0; d < D; ++d) {
            tgt[static_cast<size_t>(s) * D + d] = 0.5f + 0.4f * std::sin(0.3f * static_cast<float>(s) + 0.1f * static_cast<float>(d));
        }
    }
    std::vector<float> pred(tgt.size()), dPred(tgt.size());
    float first = 0.0f, last = 0.0f;
    for (int step = 0; step < 300; ++step) {
        net.infer(in, pred, N, false);
        const float loss = l1VelocityLoss(pred, tgt, dPred, W, T, D);
        REQUIRE(net.trainStepFromOutputGrad(in, dPred, N, 0, 1.0f, loss).ok());
        if (step == 0) {
            first = loss;
        }
        last = loss;
    }
    MESSAGE("fixed-batch loss " << first << " -> " << last);
    CHECK(last < 0.3f * first);
}
