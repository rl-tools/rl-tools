#pragma once

#include <cstddef>
#include <rl_tools/rl/environments/hyperdrone/kinematic/operations_generic.h>
#include <rl_tools/rl/environments/hyperdrone/tasks/target_frame/operations_cpu.h>
#if defined(HYPERDRONE_ENVIRONMENT_DEVICE_CUDA) && HYPERDRONE_ENVIRONMENT_DEVICE_CUDA && defined(__CUDACC__)
#include <rl_tools/rl/environments/hyperdrone/tasks/target_frame/operations_cuda.h>
#endif

namespace hyperdrone_user {
    namespace rlt = rl_tools;
    namespace l2f = rlt::rl::environments::l2f;
    namespace obs = l2f::observation;
    namespace hd = rlt::rl::environments::hyperdrone;

    using T = float;
    using TI = std::size_t;

    struct Limits {
        static constexpr T LINEAR_VELOCITY = 1.0f;
        static constexpr T YAW_RATE = 1.0f;
    };

    using REWARD_FUNCTION = l2f::parameters::reward_functions::Squared<T>;
    static constexpr T CONTROL_DT = 0.05f;
    static constexpr TI EPISODE_STEP_LIMIT = 120;
    using PARAMETERS_SPEC = l2f::ParametersBaseSpecification<T, TI, 4, EPISODE_STEP_LIMIT, REWARD_FUNCTION>;
    using PARAMETERS_TYPE = l2f::ParametersDisturbances<l2f::ParametersSpecification<T, TI, l2f::ParametersBase<PARAMETERS_SPEC>>>;

    struct DynamicsStaticParameters {
        static constexpr auto ACTION_INTERFACE = l2f::parameters::ActionInterface::DIRECT_MOTOR;
        static constexpr TI N_SUBSTEPS = 1;
        static constexpr TI EPISODE_STEP_LIMIT = hyperdrone_user::EPISODE_STEP_LIMIT;
        using STATE_BASE = l2f::StateBase<l2f::StateSpecification<T, TI>>;
        using STATE_TYPE = l2f::StateLastAction<l2f::StateSpecification<T, TI, STATE_BASE>>;
        using OBSERVATION_TYPE = obs::Position<obs::PositionSpecification<T, TI,
                obs::OrientationRotationMatrix<obs::OrientationRotationMatrixSpecification<T, TI,
                obs::LinearVelocity<obs::LinearVelocitySpecification<T, TI,
                obs::AngularVelocity<obs::AngularVelocitySpecification<T, TI>>>>>>>>;
        using OBSERVATION_TYPE_PRIVILEGED = obs::Position<obs::PositionSpecificationPrivileged<T, TI,
                obs::OrientationRotationMatrix<obs::OrientationRotationMatrixSpecificationPrivileged<T, TI,
                obs::LinearVelocity<obs::LinearVelocitySpecificationPrivileged<T, TI,
                obs::AngularVelocity<obs::AngularVelocitySpecificationPrivileged<T, TI>>>>>>>>;
        static constexpr bool PRIVILEGED_OBSERVATION_NOISE = false;
        using PARAMETERS = PARAMETERS_TYPE;
        static constexpr auto dynamics = l2f::parameters::dynamics::registry<l2f::parameters::dynamics::REGISTRY::crazyflie, PARAMETERS_SPEC>;
        static constexpr typename PARAMETERS_TYPE::Integration integration = {CONTROL_DT};
        static constexpr REWARD_FUNCTION reward_function = {
            false,
            0.5f,
            2.0f,
            -5.0f,
            4.0f,
            0.0f,
            0.5f,
            0.14f,
            0.07f,
            0.025f,
            0.012f,
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.30f, 0.30f, 0.30f, 0.30f},
            0.0f
        };
        static constexpr typename PARAMETERS_TYPE::MDP::Initialization init = {
            0.0f,
            0.5f,
            0.5235988f,
            0.0f,
            0.0f,
            true,
            -1.0f,
            1.0f
        };
        static constexpr typename PARAMETERS_TYPE::MDP::Termination termination = {
            true,
            1.0f,
            0.0f,
            10.0f,
            35.0f,
            10000.0f,
            50000.0f
        };
        static constexpr typename PARAMETERS_TYPE::MDP mdp = {init, reward_function, {}, {}, termination};
        static constexpr typename PARAMETERS_TYPE::Disturbances disturbances = {{0, 0}, {0, 0}};
        static constexpr PARAMETERS_TYPE PARAMETER_VALUES = {{dynamics, integration, mdp}, disturbances};
        static constexpr T STATE_LIMIT_POSITION_X = 100000;
        static constexpr T STATE_LIMIT_POSITION_Y = 100000;
        static constexpr T STATE_LIMIT_POSITION_Z = 100000;
        static constexpr T STATE_LIMIT_VELOCITY_X = 100000;
        static constexpr T STATE_LIMIT_VELOCITY_Y = 100000;
        static constexpr T STATE_LIMIT_VELOCITY_Z = 100000;
        static constexpr T STATE_LIMIT_ANGULAR_VELOCITY_X = 100000;
        static constexpr T STATE_LIMIT_ANGULAR_VELOCITY_Y = 100000;
        static constexpr T STATE_LIMIT_ANGULAR_VELOCITY_Z = 100000;
    };

    struct WorldSpec: hd::Specification<T, TI, DynamicsStaticParameters> {
        template <typename DYNAMICS_SPEC>
        using DYNAMICS_ENV = hd::KinematicMultirotor<DYNAMICS_SPEC, Limits>;
        using CAMERA_OUTPUTS = hd::CameraOutputs<rlt::hyperlux::outputs::List<rlt::hyperlux::outputs::RGB<rlt::hyperlux::outputs::format::Float32>>>;
        using OBSERVATION = hd::ImageObservation<0>;
        static constexpr TI N_CAMERA_AGENTS = 1;
        static constexpr TI INSTANCES_PER_WORLD = 32;
        static constexpr TI CAM_WIDTH = 64;
        static constexpr TI CAM_HEIGHT = 40;
        static constexpr TI HISTORY_LENGTH = 8;
        using SHADING = rlt::hyperlux::High;
        static constexpr bool ENABLE_ANTI_ALIASING = true;
        static constexpr TI ANTI_ALIASING_GRID_SIZE = 2;
        static constexpr T BRIGHTNESS_RANDOMIZATION_RANGE = 0.0f;
    };

    using BASE_WORLD = hd::World<WorldSpec>;

    struct TaskSpec: hd::tasks::target_frame::Specification<BASE_WORLD> {
        static constexpr TI IMAGE_STACK_N = 2;
        static constexpr TI IMAGE_STACK_STRIDE = 1;
        static constexpr TI PAD_CHANNELS_TO = 0;
        static constexpr T TARGET_FRAME_ROLL_PITCH_RANDOMIZATION_RANGE = 0.0f;
        static constexpr T TARGET_FRAME_BRIGHTNESS_MISMATCH_RANGE = 0.0f;
        static constexpr TI TARGET_BANK_REFRESH_STEPS = 16;
    };

    using WORLD = hd::tasks::target_frame::World<TaskSpec>;
}
