#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/rl/environments/hyperdrone/tasks/target_frame/operations_cpu.h>
#include <rl_tools/hyperlux/datasets/procthor/catalog.h>

#include <emscripten.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <string>

// The playable target-frame task: the page runs the task World over the kinematic body with one instance through the verbs a trainer uses, and the player acts as the policy, seeing its observation (current frame | target frame) and commanding [linear_velocity (3), yaw_rate]
namespace rl_tools::rl::environments::hyperdrone::tasks::target_frame::web {
    using DEVICE = devices::DEVICE_FACTORY<>;
    using TI = DEVICE::index_t;
    using T = float;
    using RNG = DEVICE::SPEC::RANDOM::ENGINE<>;
    namespace l2f = rl::environments::l2f;
    namespace obs = l2f::observation;

    constexpr int API_VERSION = 1;
    constexpr TI CONTROL_RATE = 100; // Hz, as the on-policy trainer
    constexpr TI EPISODE_SECONDS = 60;
    constexpr T CAMERA_FOV = 79.6; // degrees, as the on-policy trainer
    constexpr T MAX_POSITION_OFFSET = 0.5; // m per axis: the start stays within the 1 m clearance the scene placement guarantees around the target
    constexpr TI MAX_TICKS_PER_FRAME = 10;
    constexpr double FRAME_PERIOD = 1.0 / 60.0;
    // [linear_velocity (3), yaw_rate, next_round, active, max_position_offset (m), max_yaw_offset (rad)]
    constexpr TI INPUT_DIM = 8;

    struct DynamicsStaticParameters {
        using REWARD_FUNCTION = l2f::parameters::reward_functions::Squared<T>;
        static constexpr TI EPISODE_STEP_LIMIT = EPISODE_SECONDS * CONTROL_RATE;
        using PARAMETERS_SPEC = l2f::ParametersBaseSpecification<T, TI, 4, EPISODE_STEP_LIMIT, REWARD_FUNCTION>;
        using PARAMETERS_TYPE = l2f::ParametersBase<PARAMETERS_SPEC>;
        static constexpr auto ACTION_INTERFACE = l2f::parameters::ActionInterface::DIRECT_MOTOR;
        static constexpr TI N_SUBSTEPS = 1;
        using STATE_TYPE = l2f::StateBase<l2f::StateSpecification<T, TI>>;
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
        static constexpr auto dynamics = l2f::parameters::dynamics::registry<l2f::parameters::dynamics::REGISTRY::crazyflie_openmv, PARAMETERS_SPEC>;
        static constexpr typename PARAMETERS_TYPE::Integration integration = {(T)1 / (T)CONTROL_RATE};
        // each round overwrites max_position and max_angle (the yaw offset of the kinematic body) with the player's difficulty
        static constexpr typename PARAMETERS_TYPE::MDP::Initialization init = {0, 0.25, 0.5, 0, 0, true, -1, 1};
        // leaving the 1 m box around the target ends the round, as in the on-policy trainer: the kinematic body has no collisions, and the box keeps it in the clear space around the target
        static constexpr typename PARAMETERS_TYPE::MDP::Termination termination = {true, 1, 0, 10, 35, 10000, 50000};
        static constexpr typename PARAMETERS_TYPE::MDP mdp = {init, REWARD_FUNCTION{}, {}, {}, termination};
        static constexpr PARAMETERS_TYPE PARAMETER_VALUES = {dynamics, integration, mdp};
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
    struct WorldSpecification: hyperdrone::Specification<T, TI, DynamicsStaticParameters> {
        template <typename DYNAMICS_SPEC>
        using DYNAMICS_ENV = KinematicMultirotor<DYNAMICS_SPEC>;
        static constexpr TI INSTANCES_PER_WORLD = 1;
        static constexpr TI N_CAMERA_AGENTS = 1;
        // the on-policy trainer's 80x50 at 4x: the page's robot view box-filters back to it
        static constexpr TI CAM_WIDTH = 320;
        static constexpr TI CAM_HEIGHT = 200;
        static constexpr TI NUM_PROBES = 64;
        using SHADING = hyperlux::High;
    };
    using BASE_WORLD = hyperdrone::World<WorldSpecification>;
    struct TaskSpecification: target_frame::Specification<BASE_WORLD> {
        static constexpr TI TARGET_BANK_REFRESH_STEPS = 1;
    };
    using WORLD = target_frame::World<TaskSpecification>;
    using ENVIRONMENT = HyperDrone<WORLD, 1>;
    static_assert(WORLD::ACTION_DIM == 4 && WORLD::OBSERVATION_CHANNELS == 6);

    struct Game {
        ENVIRONMENT environment;
        RNG rng;
        Tensor<tensor::Specification<typename WORLD::Parameters, TI, tensor::Shape<TI, 1>>> parameters;
        Tensor<tensor::Specification<typename WORLD::State, TI, tensor::Shape<TI, 1>>> states, next_states;
        Tensor<tensor::Specification<T, TI, tensor::Shape<TI, 1, WORLD::ACTION_DIM>>> actions;
        Tensor<tensor::Specification<T, TI, tensor::Shape<TI, 1, WORLD::OBSERVATION_DIM>>> observations;
        Tensor<tensor::Specification<bool, TI, tensor::Shape<TI, 1>>> reset_mask, terminated;
        TI step = 0;
        bool over = false; // terminated or truncated: the round holds until the next one starts
    };
}

namespace web = rl_tools::rl::environments::hyperdrone::tasks::target_frame::web;

namespace rl_tools {
    void malloc(web::DEVICE& device, web::Game& game) {
        malloc(device, game.environment);
        malloc(device, game.rng);
        malloc(device, game.parameters);
        malloc(device, game.states);
        malloc(device, game.next_states);
        malloc(device, game.actions);
        malloc(device, game.observations);
        malloc(device, game.reset_mask);
        malloc(device, game.terminated);
    }
    void free(web::DEVICE& device, web::Game& game) {
        free(device, game.terminated);
        free(device, game.reset_mask);
        free(device, game.observations);
        free(device, game.actions);
        free(device, game.next_states);
        free(device, game.states);
        free(device, game.parameters);
        free(device, game.rng);
        free(device, game.environment);
    }
    void init(web::DEVICE& device, web::Game& game, const std::string& scene_path, uint32_t seed) {
        game.environment.worlds[0].parameters.agents[0].cameras[0].fov = web::CAMERA_FOV;
        hyperlux::datasets::procthor::GLB dataset{{}, {scene_path}};
        init(device, game.environment, dataset);
        init(device, game.rng, seed);
    }
    // a new round: the offsets are the trainer's curriculum knobs, written into the drone table entry every reset copies its dynamics from
    void reset(web::DEVICE& device, web::Game& game, web::T max_position_offset, web::T max_yaw_offset) {
        auto& init = get_ref(device, game.environment.worlds[0].drone_parameters, (web::TI)0).dynamics.mdp.init;
        init.max_position = std::clamp(max_position_offset, (web::T)0, web::MAX_POSITION_OFFSET);
        init.max_angle = std::clamp(max_yaw_offset, (web::T)0, math::PI<web::T>);
        set_all(device, game.reset_mask, true);
        sample_initial_parameters(device, game.environment, game.parameters, game.reset_mask, game.rng);
        sample_initial_state(device, game.environment, game.parameters, game.states, game.reset_mask, game.rng);
        set_all(device, game.reset_mask, false);
        set_all(device, game.terminated, false);
        game.step = 0;
        game.over = false;
    }
    // intermediate control ticks integrate the dynamics alone, the last one advances the frame history (one render per displayed frame)
    void step(web::DEVICE& device, web::Game& game, const float command[4], web::TI ticks) {
        auto& world = game.environment.worlds[0];
        for (web::TI action_i = 0; action_i < web::WORLD::ACTION_DIM; action_i++) {
            set(device, game.actions, std::clamp((web::T)command[action_i], (web::T)-1, (web::T)1), (web::TI)0, action_i);
        }
        auto actions = matrix_view(device, game.actions);
        for (web::TI tick_i = 0; tick_i < ticks; tick_i++) {
            if (tick_i + 1 < ticks) {
                step(device, world, get_ref(device, game.parameters, (web::TI)0), get_ref(device, game.states, (web::TI)0), actions, get_ref(device, game.next_states, (web::TI)0), game.rng);
            } else {
                step(device, game.environment, game.parameters, game.states, game.actions, game.next_states, game.rng);
            }
            copy(device, device, game.next_states, game.states);
        }
        game.step += ticks;
        terminated(device, game.environment, game.parameters, game.states, game.terminated, game.rng);
        game.over = get(device, game.terminated, (web::TI)0) || game.step >= web::DynamicsStaticParameters::EPISODE_STEP_LIMIT;
    }
}

static void status(const char* message) {
    EM_ASM({
        if(Module.rlt_status) {
            Module.rlt_status(UTF8ToString($0));
        }
    }, message);
}
static void read_input(float input[web::INPUT_DIM]) {
    EM_ASM({
        const input = Module.rlt_input();
        for(let i = 0; i < $1; i++) {
            HEAPF32[($0 >> 2) + i] = input[i];
        }
    }, input, (int)web::INPUT_DIM);
}
// the observation (HWC, channels [current frame (3) | target frame (3)]) and the privileged pose error: the target frame is the dynamics origin, level and facing +x, so its offset in the level body frame and the yaw error follow from the state alone
static void publish(web::DEVICE& device, web::Game& game) {
    using namespace rl_tools;
    observe(device, game.environment, game.parameters, game.states, typename web::WORLD::Observation{}, game.observations, game.rng);
    const auto& state = get_ref(device, game.states, (web::TI)0);
    const web::T yaw = math::atan2(device.math, 2 * state.orientation[0] * state.orientation[3], state.orientation[0] * state.orientation[0] - state.orientation[3] * state.orientation[3]);
    const web::T yaw_cos = math::cos(device.math, yaw), yaw_sin = math::sin(device.math, yaw);
    const web::T target[3] = {
        -(yaw_cos * state.position[0] + yaw_sin * state.position[1]),
        yaw_sin * state.position[0] - yaw_cos * state.position[1],
        -state.position[2]
    };
    const double dt = get_ref(device, game.parameters, (web::TI)0).agents[0].dynamics.integration.dt;
    const bool terminated = get(device, game.terminated, (web::TI)0);
    EM_ASM({
        Module.rlt_frame($0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10);
    }, data(game.observations), (int)web::WorldSpecification::CAM_WIDTH, (int)web::WorldSpecification::CAM_HEIGHT, (int)web::WORLD::OBSERVATION_CHANNELS,
        target[0], target[1], target[2], -yaw, game.step * dt, (int)terminated, (int)(game.over && !terminated));
}

static int run(const char* scene_path, int max_frames, uint32_t seed) {
    using namespace rl_tools;
    web::DEVICE device;
    init(device);
    web::Game game;
    malloc(device, game);
    status("Loading the scene and finding clear target poses…");
    init(device, game, scene_path, seed);
    float input[web::INPUT_DIM] = {};
    read_input(input);
    reset(device, game, input[6], input[7]);
    publish(device, game);
    status(max_frames > 0 ? "Rendering…" : "Ready");
    const double dt = get_ref(device, game.parameters, (web::TI)0).agents[0].dynamics.integration.dt;
    double previous_ms = emscripten_get_now();
    double accumulator = 0;
    for (int frame = 0; max_frames <= 0 || frame < max_frames;) {
        read_input(input);
        const double now_ms = emscripten_get_now();
        if (input[4] != 0 || (max_frames > 0 && game.over)) {
            reset(device, game, input[6], input[7]);
            publish(device, game);
            accumulator = 0;
        }
        const bool active = (max_frames > 0 || input[5] != 0) && !game.over;
        if (active) {
            accumulator += max_frames > 0 ? web::FRAME_PERIOD : std::min((now_ms - previous_ms) / 1000.0, 0.1);
        }
        else {
            accumulator = 0;
        }
        previous_ms = now_ms;
        const web::TI ticks = std::min((web::TI)(accumulator / dt), web::MAX_TICKS_PER_FRAME);
        accumulator = std::min(accumulator - ticks * dt, dt);
        if (ticks > 0) {
            step(device, game, input, ticks);
            publish(device, game);
            frame++;
        }
        const double elapsed_ms = emscripten_get_now() - now_ms;
        emscripten_sleep(active ? (int)std::max(1.0, web::FRAME_PERIOD * 1000.0 - elapsed_ms) : 16);
    }
    free(device, game);
    return 0;
}

extern "C" EMSCRIPTEN_KEEPALIVE int target_frame_api_version() {
    return web::API_VERSION;
}

extern "C" EMSCRIPTEN_KEEPALIVE const char* target_frame_scenes() {
    static const std::string catalog = [] {
        auto scenes = nlohmann::json::array();
        for (const auto& scene: rl_tools::hyperlux::datasets::procthor::Train200::SCENES) {
            scenes.push_back({{"name", scene.id}, {"reference", scene.reference}});
        }
        return scenes.dump();
    }();
    return catalog.c_str();
}

extern "C" EMSCRIPTEN_KEEPALIVE int target_frame_run(const char* scene_path, int max_frames, uint32_t seed) {
    return run(scene_path, max_frames, seed);
}

int main() {
    return 0;
}
