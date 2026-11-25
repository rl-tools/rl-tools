#include "../../../version.h"
#include "../../../rl_tools.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_HYPERLUX_DATASETS_HYPERDRONE_ORIGINALS_CATALOG_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_HYPERLUX_DATASETS_HYPERDRONE_ORIGINALS_CATALOG_H

#include "../catalog.h"
#include "../glb/glb.h"
#include <cstddef>

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::hyperlux::datasets::hyperdrone_originals {
    struct Dataset {
        using LOADER = glb::Dataset;
        using Corpus = LOADER::Corpus;
        static constexpr const char* SEGMENTATION_TAXONOMY = "rl-tools-warehouse";
        static constexpr const char* NAME = "hyperdrone-originals";
        static constexpr const char* SOURCE = "hyperdrone-originals";
        static constexpr const char* SPLIT = "";
        static constexpr const char* REPRESENTATION = "glb";
        inline static constexpr SceneReference SCENES[] = {
            {"Warehouse", "conta:77d055df9fe567fd73201bd925647a65851b0642"},
            {"Forest", "conta:edc4844529111a92755b95b3d845d61bb1faa04c"},
        };
        static constexpr std::size_t NUM_SCENES = sizeof(SCENES) / sizeof(SCENES[0]);
    };
}
RL_TOOLS_NAMESPACE_WRAPPER_END

#endif
