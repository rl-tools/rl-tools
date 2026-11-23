#include "../../../../../version.h"
#include "../../../../../rl_tools.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_DRONE_RACING_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_DRONE_RACING_H

#include "../../world.h"
#include "types.h"
#include <vector>

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments::hyperdrone::tasks::drone_racing {
    template<typename T>
    struct StartRange {
        T minimum_fraction = 0.48, maximum_fraction = 0.82;
    };

    template<typename BASE, typename INDEX>
    struct RaceState: BASE {
        using T = typename BASE::T;
        InertialState<T> inertial;
        INDEX target, passed;
        bool missed;
    };

    template<typename BASE>
    struct World: BASE {
        using NEXT_WORLD = BASE;
        using TI = typename BASE::TI;
        using State = RaceState<typename BASE::State, TI>;
        using Observation = CameraIMU<TI, BASE::SPEC::CAM_WIDTH, BASE::SPEC::CAM_HEIGHT>;
        struct ObservationPrivileged {
            static constexpr TI DIM = 21;
            using SHAPE = tensor::Shape<TI, DIM>;
        };
        std::vector<Course<typename BASE::T>> courses;
        StartRange<typename BASE::T> starts;
    };
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
