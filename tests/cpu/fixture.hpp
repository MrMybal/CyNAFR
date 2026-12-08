// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Shared, lazily trained Tiny model (CPU) used by the phoneme / silence / emotion tests.

#pragma once

#include "cynafr/core/model.hpp"
#include "cynafr/train/trainer.hpp"

#include <memory>

namespace cynafr::test {

struct TrainedFixture {
    std::shared_ptr<const AfrModel> model;
    std::shared_ptr<const AfrTrainingSet> train;
    std::shared_ptr<const AfrTrainingSet> validation;
    float firstLoss = 0.0f;
    float lastLoss = 0.0f;
    AfrEvalReport validationReport{};
    double trainSeconds = 0.0;
};

const TrainedFixture& trainedFixture();

} // namespace cynafr::test
