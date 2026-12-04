#include "../../../version.h"
#include "../../../rl_tools.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_HYPERLUX_DATASETS_ORIGINALS_OPERATIONS_CPU_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_HYPERLUX_DATASETS_ORIGINALS_OPERATIONS_CPU_H

#include "catalog.h"
#include "../glb/operations_cpu.h"

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools {
    template <typename DEVICE>
    void enumerate(DEVICE&, const hyperlux::datasets::originals::Dataset& dataset, hyperlux::datasets::originals::Dataset::Corpus& corpus) {
        corpus.references.clear();
        for(const auto& scene : dataset.SCENES) {
            corpus.references.emplace_back(scene.reference);
        }
    }

    template <typename SHADING = hyperlux::VeryHigh, bool HAS_RGB = true, typename DEVICE, typename T, typename MODE = mode::Default<>>
    bool load(DEVICE& device, const hyperlux::datasets::originals::Dataset&, const hyperlux::datasets::originals::Dataset::Corpus& corpus, size_t index, hyperlux::Bundle<T>& bundle, const Mode<MODE>& mode = Mode<MODE>{}) {
        using LOADER = hyperlux::datasets::originals::Dataset::LOADER;
        return load<SHADING, HAS_RGB>(device, LOADER{}, corpus, index, bundle, mode);
    }
}
RL_TOOLS_NAMESPACE_WRAPPER_END

#endif
