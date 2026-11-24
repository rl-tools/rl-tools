#include "../../../../../version.h"
#include "../../../../../rl_tools.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_TYPES_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_TYPES_H

#include "../../../../../containers/tensor/tensor.h"

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments::hyperdrone::tasks::drone_racing {
    template<typename T>
    struct Track {
        static constexpr unsigned GATES = 4;
        static constexpr T DEPTH = 1.05;
        static constexpr T SPEED_SCALE = 2.7;
    };

    template<typename T>
    struct Gate {
        T x, y, z, nx, ny, roll_cos, roll_sin;
        T half_width, half_height, rail;
    };

    template<typename T>
    struct Course {
        Gate<T> gates[Track<T>::GATES];
    };

    template<typename T>
    struct InertialState {
        T attitude[4] = {1,0,0,0};
        T velocity[3] = {};
        T displacement[3] = {};
    };

    template<typename TI, TI W, TI H>
    struct CameraIMU {
        static constexpr TI CAM_WIDTH = W, CAM_HEIGHT = H, CELL = 3;
        static_assert(W%CELL == 0 && H%CELL == 0);
        static constexpr TI WIDTH = W/CELL, HEIGHT = H/CELL;
        static constexpr TI IMAGE = WIDTH*HEIGHT*2, DIM = IMAGE+17;
        using SHAPE = tensor::Shape<TI, DIM>;
    };
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
