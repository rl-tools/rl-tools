#pragma once
namespace config {
    using T = float;
    using TYPE_POLICY = rl_tools::numeric_types::Policy<T>;
    using TI = DEVICE::index_t;
    namespace hd = rl_tools::rl::environments::hyperdrone;
    struct Dynamics: hd::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI> {
        static constexpr TI N_SUBSTEPS = 4;
        static constexpr auto PARAMETER_VALUES = []{
            auto parameters = hd::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI>::PARAMETER_VALUES;
            parameters.dynamics = rl_tools::rl::environments::l2f::parameters::dynamics::crazyflie_brushless<T, TI>;
            parameters.integration.dt = 0.04f;
            return parameters;
        }();
    };
    constexpr TI N_ENVIRONMENTS = 512, ROLLOUT_STEPS = 32, BATCH_SIZE = 512;
    constexpr TI CAM_WIDTH = 48, CAM_HEIGHT = 30, N_EXAMPLES = 4;
    constexpr TI ITERATIONS = 15000;
    constexpr TI EPISODE_STEP_LIMIT = 1100;
    constexpr TI WORLDS = 4, TRAIN_SLOTS = 12, TEST_SLOTS = 4;
    constexpr TI ROLLOUTS_PER_SCENE = 36;
    constexpr unsigned TRAIN_FIRST = 81000, TEST_FIRST = 142800;
    constexpr TI ACTOR_HIDDEN_DIM = 96, CRITIC_HIDDEN_DIM = 64;
    struct ADAM_PARAMETERS: rl_tools::nn::optimizers::adam::DEFAULT_PARAMETERS_TENSORFLOW<TYPE_POLICY> {
        static constexpr T ALPHA = 0.0005f;
    };
    struct PPO_PARAMETERS: rl_tools::rl::algorithms::ppo::DefaultParameters<TYPE_POLICY, TI, BATCH_SIZE> {
        static constexpr TI N_EPOCHS = 3;
        static constexpr T GAMMA = 0.985f;
        static constexpr T INITIAL_ACTION_STD = 0.24f;
        static constexpr T ACTION_ENTROPY_COEFFICIENT = 0.001f;
        static constexpr bool SHUFFLE_EPOCH = false;
        static constexpr bool BOOTSTRAP_TRUNCATIONS = false;
    };
}
