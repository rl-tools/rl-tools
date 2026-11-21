#define RL_TOOLS_OPERATIONS_CPU_MUX_INCLUDE_CUDA
#include <rl_tools/operations/cpu_mux.h>
#include <metra/metra.h>
#include <rl_tools/random/operations_generic_array.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_cuda.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn/layers/standardize/operations_generic.h>
#include <rl_tools/nn/layers/standardize/operations_cuda.h>
#include <rl_tools/nn/layers/conv2d/operations_generic.h>
#include <rl_tools/nn/layers/conv2d/operations_cuda.h>
#include <rl_tools/nn/layers/dense/operations_generic.h>
#include <rl_tools/nn/layers/dense/operations_cuda.h>
#include <rl_tools/nn/layers/flatten/operations_generic.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_cuda.h>
#include <rl_tools/nn/loss_functions/mse/operations_generic.h>
#include <rl_tools/nn/loss_functions/mse/operations_cuda.h>

#include <rl_tools/rl/environments/hyperdrone/tasks/target_frame/operations_cpu.h>
#include <rl_tools/rl/environments/hyperdrone/tasks/target_frame/operations_cuda.h>
#include <rl_tools/hyperlux/datasets/procthor/operations_cpu.h>
#include <rl_tools/hyperlux/datasets/hssd/operations_cpu.h>

#include <rl_tools/rl/components/on_policy_runner/operations_cpu_mux.h>
#include <rl_tools/rl/algorithms/ppo/operations_cuda.h>
#include <rl_tools/rl/algorithms/ppo/operations_generic.h>

#include <rl_tools/utils/extrack/operations_cpu.h>
#include <rl_tools/persist/backends/tar/operations_cpu.h>
#include <rl_tools/nn/layers/dense/persist.h>
#include <rl_tools/nn/layers/conv2d/persist.h>
#include <rl_tools/nn/layers/standardize/persist.h>
#include <rl_tools/nn/layers/flatten/persist.h>
#include <rl_tools/nn_models/mlp/persist.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/persist.h>
#include <rl_tools/nn_models/sequential/persist.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace rlt = rl_tools;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU_SPEC = rlt::hyperlux::device::Specification<rlt::devices::DefaultCUDASpecification, DEVICE>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<DEVICE_GPU_SPEC>;

#include "config.h"
#include "../scenes.h"

namespace config = rlt::rl::environments::hyperdrone::tasks::target_frame::kinematic;
namespace hd = rlt::rl::environments::hyperdrone;
using T = config::T;
using TI = config::TI;
using TYPE_POLICY = config::TYPE_POLICY;
using RNG = typename DEVICE::SPEC::RANDOM::ENGINE<>;
using RNG_GPU = typename DEVICE_GPU::SPEC::RANDOM::ENGINE<>;

struct WORLD_SPEC: hd::Specification<T, TI, config::DynamicsStaticParameters>{
    template <typename DYNAMICS_SPEC>
    using DYNAMICS_ENV = hd::KinematicMultirotor<DYNAMICS_SPEC>;
    static constexpr TI N_CAMERA_AGENTS = 1;
    static constexpr TI INSTANCES_PER_WORLD = config::N_ENVIRONMENTS_PER_SCENE;
    static constexpr TI CAM_WIDTH = config::CAM_WIDTH;
    static constexpr TI CAM_HEIGHT = config::CAM_HEIGHT;
    static constexpr TI NUM_PROBES = 64;
    using SHADING = rlt::hyperlux::High;
    // 2x2 supersampling: the actor resolves translations of a few pixels
    static constexpr bool ENABLE_ANTI_ALIASING = true;
    static constexpr TI ANTI_ALIASING_GRID_SIZE = 2;
};
using BASE_WORLD = hd::World<WORLD_SPEC>;
struct TASK_SPEC: hd::tasks::target_frame::Specification<BASE_WORLD>{
    static constexpr TI PAD_CHANNELS_TO = 8;
};
using TASK_WORLD = hd::tasks::target_frame::World<TASK_SPEC>;
using ENVIRONMENT = rlt::rl::environments::HyperDrone<TASK_WORLD, config::N_ACTIVE_SCENES>;
static_assert(ENVIRONMENT::INSTANCES == config::N_ENVIRONMENTS);
using ACTOR_OBSERVATION = rlt::utils::typing::conditional_t<config::IMAGE_ACTOR, typename ENVIRONMENT::Observation, typename ENVIRONMENT::ObservationPrivileged>;
static constexpr TI ACTION_DIM = ENVIRONMENT::ACTION_DIM;

namespace layers = rlt::nn::layers;
namespace models = rlt::nn_models;
constexpr auto RELU = rlt::nn::activation_functions::ActivationFunction::RELU;
template <TI CHANNELS, TI KERNEL>
using CONV = layers::conv2d::BindConfiguration<layers::conv2d::Configuration<TYPE_POLICY, TI, CHANNELS, KERNEL, KERNEL, 2, 2, KERNEL / 2, KERNEL / 2, RELU>>;
using ACTOR_HEAD = models::mlp_unconditional_stddev::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, ACTION_DIM, 3, config::ACTOR_HIDDEN_DIM, RELU, rlt::nn::activation_functions::IDENTITY>>;
// current and target frame stacked along the channels; 5x5 kernels after the first layer widen the final receptive field to 59 of the 80 pixels, so content shifted by a yaw offset still meets its target counterpart
using IMAGE_ACTOR_MODULE = models::sequential::Module<CONV<config::CNN_CHANNELS, 3>, CONV<2 * config::CNN_CHANNELS, 5>, CONV<4 * config::CNN_CHANNELS, 5>, CONV<8 * config::CNN_CHANNELS, 5>,
    layers::flatten::BindConfiguration<layers::flatten::Configuration<TYPE_POLICY, TI>>,
    layers::dense::BindConfiguration<layers::dense::Configuration<TYPE_POLICY, TI, config::IMAGE_EMBEDDING_DIM, RELU>>,
    ACTOR_HEAD>;
using ACTOR_MODULE = rlt::utils::typing::conditional_t<config::IMAGE_ACTOR, IMAGE_ACTOR_MODULE, models::sequential::Module<ACTOR_HEAD>>;
using CRITIC_MODULE = models::sequential::Module<models::mlp::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, 1, 3, config::CRITIC_HIDDEN_DIM, RELU, rlt::nn::activation_functions::IDENTITY>>>;
template <typename OBSERVATION, TI BATCH>
using INPUT_SHAPE = rlt::tensor::Prepend<rlt::tensor::Prepend<typename OBSERVATION::SHAPE, BATCH>, 1>;
using CAPABILITY_ADAM = rlt::nn::capability::Gradient<rlt::nn::parameters::Adam, true>;
using CAPABILITY_FORWARD = rlt::nn::capability::Forward<true>;
using ACTOR_TYPE = models::sequential::Build<CAPABILITY_ADAM, ACTOR_MODULE, INPUT_SHAPE<ACTOR_OBSERVATION, config::BATCH_SIZE>>;
using CRITIC_TYPE = models::sequential::Build<CAPABILITY_ADAM, CRITIC_MODULE, INPUT_SHAPE<typename ENVIRONMENT::ObservationPrivileged, config::BATCH_SIZE>>;
// the CUDA convolution fixes its batch at compile time: rollouts and checkpoint examples evaluate forward-only copies
using ROLLOUT_ACTOR_TYPE = typename ACTOR_TYPE::template CHANGE_CAPABILITY<CAPABILITY_FORWARD>::template CHANGE_BATCH_SIZE<TI, config::N_ENVIRONMENTS>;
using CHECKPOINT_ACTOR_TYPE = typename ACTOR_TYPE::template CHANGE_CAPABILITY<CAPABILITY_FORWARD>::template CHANGE_BATCH_SIZE<TI, config::N_EXAMPLES>;

using OPTIMIZER = rlt::nn::optimizers::Adam<rlt::nn::optimizers::adam::Specification<TYPE_POLICY, TI, config::ADAM_PARAMETERS, true>>;
using PPO_SPEC = rlt::rl::algorithms::ppo::Specification<TYPE_POLICY, TI, ENVIRONMENT, ACTOR_TYPE, CRITIC_TYPE, config::PPO_PARAMETERS>;
using PPO_TYPE = rlt::rl::algorithms::PPO<PPO_SPEC>;
using PPO_BUFFERS = rlt::rl::algorithms::ppo::Buffers<rlt::rl::algorithms::ppo::BufferSpecification<PPO_SPEC, true>>;
namespace on_policy_runner = rlt::rl::components::on_policy_runner;
using RUNNER_SPEC = on_policy_runner::Specification<TYPE_POLICY, ENVIRONMENT, typename ROLLOUT_ACTOR_TYPE::template State<true>, ACTOR_OBSERVATION, typename ENVIRONMENT::ObservationPrivileged, T, T, config::EPISODE_STEP_LIMIT, config::PPO_PARAMETERS::TRUNCATE_ON_EACH_ITERATION, true, config::PPO_PARAMETERS::BOOTSTRAP_TRUNCATIONS || config::PPO_PARAMETERS::IGNORE_TERMINATION>;
using RUNNER = rlt::rl::components::OnPolicyRunner<RUNNER_SPEC>;
using RUNNER_BUFFER = on_policy_runner::Buffer<RUNNER_SPEC>;
using DATASET_SPEC = on_policy_runner::DatasetSpecification<RUNNER_SPEC, config::ROLLOUT_STEPS, true>;
using DATASET = on_policy_runner::Dataset<DATASET_SPEC>;
static constexpr TI STEPS_TOTAL = DATASET_SPEC::STEPS_TOTAL;
static constexpr TI PRIVILEGED_DIM = ENVIRONMENT::ObservationPrivileged::DIM;

// a privileged observation row starts with the position relative to the target, then the row-major rotation matrix
template <typename PRIVILEGED>
T target_distance(const PRIVILEGED& privileged, TI row){
    return std::sqrt(rlt::get(privileged, row, 0) * rlt::get(privileged, row, 0) + rlt::get(privileged, row, 1) * rlt::get(privileged, row, 1) + rlt::get(privileged, row, 2) * rlt::get(privileged, row, 2));
}
template <typename PRIVILEGED>
T target_yaw(const PRIVILEGED& privileged, TI row){
    return std::atan2(rlt::get(privileged, row, 6), rlt::get(privileged, row, 3));
}

// the curriculum level's start offsets, written into every World's drone table so new episodes draw from them
template <typename NOMINAL>
void apply_level(DEVICE_GPU& device_gpu, DEVICE& device, ENVIRONMENT& env, NOMINAL& nominal, TI level){
    const T progress = (T)level / (T)(config::CURRICULUM_LEVELS - 1);
    auto& init = rlt::get_ref(device, nominal, (TI)0).dynamics.mdp.init;
    init.max_position = config::MAX_POSITION_OFFSET_FIRST + progress * (config::MAX_POSITION_OFFSET_LAST - config::MAX_POSITION_OFFSET_FIRST);
    init.max_angle = config::MAX_YAW_OFFSET_FIRST + progress * (config::MAX_YAW_OFFSET_LAST - config::MAX_YAW_OFFSET_FIRST);
    for(TI world_i = 0; world_i < config::N_ACTIVE_SCENES; world_i++){
        rlt::copy(device, device_gpu, nominal, env.worlds[world_i].drone_parameters);
    }
}

// smoothness: each reward with both neighbors in its episode and rollout (rows [step, environment]) loses weight (|μ_t - m_t|² + 2 (a_t - μ_t)·(μ_t - m_t)), μ the rollout's mean commands, a the sampled ones and m_t the midpoint of the neighbors' means. Its expectation over the exploration noise is |μ_t - m_t|², so it penalizes alternating mean commands but not constant accelerations, and unlike a |a_t - a_t-1|² reward it does not tax the noise, whose tax collapses σ and stalls the curriculum
template <typename ACTIONS, typename SCALARS>
void smooth_rewards(DEVICE_GPU& device_gpu, DEVICE& device, DATASET& dataset, ACTIONS& actions, ACTIONS& means, SCALARS& rewards, SCALARS& truncated, T weight){
    constexpr TI N = config::N_ENVIRONMENTS;
    rlt::copy(device_gpu, device, dataset.actions, actions);
    rlt::copy(device_gpu, device, dataset.actions_mean, means);
    rlt::copy(device_gpu, device, dataset.rewards, rewards);
    rlt::copy(device_gpu, device, dataset.truncated, truncated);
    for(TI row = N; row + N < STEPS_TOTAL; row++){
        if(rlt::get(truncated, row - N, 0) > (T)0.5 || rlt::get(truncated, row, 0) > (T)0.5){
            continue;
        }
        T penalty = 0;
        for(TI action_i = 0; action_i < ACTION_DIM; action_i++){
            const T mean = rlt::get(means, row, action_i);
            const T deviation = mean - (rlt::get(means, row - N, action_i) + rlt::get(means, row + N, action_i)) / 2;
            const T noise = rlt::get(actions, row, action_i) - mean;
            penalty += deviation * deviation + 2 * noise * deviation;
        }
        rlt::set(rewards, row, 0, rlt::get(rewards, row, 0) - weight * penalty);
    }
    rlt::copy(device, device_gpu, rewards, dataset.rewards);
}

void save_checkpoint(DEVICE_GPU& device_gpu, DEVICE& device, const PPO_TYPE& ppo, const DATASET& dataset, CHECKPOINT_ACTOR_TYPE& actor, RNG& rng, const std::filesystem::path& path){
    using EXAMPLE_INPUT_SHAPE = INPUT_SHAPE<ACTOR_OBSERVATION, config::N_EXAMPLES>;
    rlt::Tensor<rlt::tensor::Specification<T, TI, rlt::tensor::Shape<TI, config::N_EXAMPLES, ACTOR_OBSERVATION::DIM>>> input;
    rlt::Tensor<rlt::tensor::Specification<T, TI, rlt::tensor::Shape<TI, 1, config::N_EXAMPLES, ACTION_DIM>>> output;
    typename CHECKPOINT_ACTOR_TYPE::template Buffer<true> buffer;
    rlt::malloc(device, input);
    rlt::malloc(device, output);
    rlt::malloc(device, buffer);
    rlt::copy(device_gpu, device, ppo.actor, actor);
    auto examples = rlt::view_range(device_gpu, dataset.all_observations, (TI)0, rlt::tensor::ViewSpec<0, config::N_EXAMPLES>{});
    rlt::copy(device_gpu, device, examples, input);
    auto input_shaped = rlt::reshape_row_major(device, input, EXAMPLE_INPUT_SHAPE{});
    rlt::evaluate(device, actor, input_shaped, output, buffer, rng, rlt::Mode<rlt::mode::Evaluation<>>{});
    rlt::persist::backends::tar::Writer writer;
    rlt::persist::backends::tar::WriterGroup<rlt::persist::backends::tar::WriterGroupSpecification<TI, decltype(writer)>> root{"", &writer};
    auto actor_group = rlt::create_group(device, root, "actor");
    rlt::set_attribute(device, actor_group, "checkpoint_name", path.string().c_str());
    rlt::save(device, actor, actor_group);
    auto example_group = rlt::create_group(device, root, "example");
    auto inputs_group = rlt::create_group(device, example_group, "inputs");
    rlt::save(device, input_shaped, inputs_group, "0");
    auto outputs_group = rlt::create_group(device, example_group, "outputs");
    rlt::save(device, output, outputs_group, "0");
    rlt::persist::backends::tar::finalize(device, writer);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file.write(writer.buffer.data(), writer.buffer.size());
    rlt::free(device, buffer);
    rlt::free(device, output);
    rlt::free(device, input);
}

// one frame per rollout step, one cell per environment (16 per row, so four rows per World): its target frame left of its current frame, as the actor sees them
static constexpr TI VIDEO_COLUMNS = 16;
static constexpr TI VIDEO_GAP = 2;
static constexpr TI VIDEO_CELL_WIDTH = 2 * config::CAM_WIDTH + VIDEO_GAP;
static constexpr TI VIDEO_CELL_HEIGHT = config::CAM_HEIGHT + VIDEO_GAP;
static constexpr TI VIDEO_WIDTH = VIDEO_COLUMNS * VIDEO_CELL_WIDTH;
static constexpr TI VIDEO_HEIGHT = (config::N_ENVIRONMENTS + VIDEO_COLUMNS - 1) / VIDEO_COLUMNS * VIDEO_CELL_HEIGHT;
template <typename OBSERVATION, typename BLOCK>
bool write_video_rollout(DEVICE_GPU& device_gpu, DEVICE& device, const DATASET& dataset, BLOCK& block, std::vector<unsigned char>& frame, FILE* pipe){
    constexpr TI CHANNELS = OBSERVATION::CHANNELS;
    for(TI step_i = 0; step_i < config::ROLLOUT_STEPS; step_i++){
        rlt::copy(device_gpu, device, rlt::view_range(device_gpu, dataset.all_observations, step_i * config::N_ENVIRONMENTS, rlt::tensor::ViewSpec<0, config::N_ENVIRONMENTS>{}), block);
        for(TI env_i = 0; env_i < config::N_ENVIRONMENTS; env_i++){
            const T* observation = rlt::data(block) + env_i * OBSERVATION::DIM;
            const TI cell_x = env_i % VIDEO_COLUMNS * VIDEO_CELL_WIDTH;
            const TI cell_y = env_i / VIDEO_COLUMNS * VIDEO_CELL_HEIGHT;
            for(TI y = 0; y < config::CAM_HEIGHT; y++){
                for(TI x = 0; x < config::CAM_WIDTH; x++){
                    const T* pixel = observation + (y * config::CAM_WIDTH + x) * CHANNELS;
                    unsigned char* target = frame.data() + ((cell_y + y) * VIDEO_WIDTH + cell_x + x) * 3;
                    unsigned char* current = target + config::CAM_WIDTH * 3;
                    for(TI channel_i = 0; channel_i < 3; channel_i++){
                        target[channel_i] = (unsigned char)(std::clamp(pixel[3 + channel_i], (T)0, (T)1) * 255 + (T)0.5);
                        current[channel_i] = (unsigned char)(std::clamp(pixel[channel_i], (T)0, (T)1) * 255 + (T)0.5);
                    }
                }
            }
        }
        if(std::fwrite(frame.data(), 1, frame.size(), pipe) != frame.size()){
            return false;
        }
    }
    return true;
}

// usage: [--output-videos] <procthor_train_200 | hssd_train_125 | scene directory | scene.glb> [seed]
int main(int argc, char** argv){
    bool output_videos = false;
    std::vector<const char*> arguments;
    for(int argument_i = 1; argument_i < argc; argument_i++){
        const std::string argument = argv[argument_i];
        if(argument == "--output-videos"){
            output_videos = true;
        }
        else if(argument.rfind("--", 0) == 0){
            std::cerr << "Unknown option " << argument << "; usage: [--output-videos] <scenes> [seed]" << std::endl;
            return 1;
        }
        else{
            arguments.push_back(argv[argument_i]);
        }
    }
    if(output_videos && !config::IMAGE_ACTOR){
        std::cerr << "--output-videos records the image observations, which the state profile does not render" << std::endl;
        return 1;
    }
    const TI seed = arguments.size() > 1 ? std::atoi(arguments[1]) : 0;
    DEVICE_GPU device_gpu;
    auto& device = device_gpu.rendering;
    rlt::init(device);
    rlt::init(device_gpu);
    device.logger.verbosity = rlt::devices::logging::Verbosity::warning;
    const auto start = std::chrono::steady_clock::now();
    const auto seconds = [&](){
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };

    std::string dataset_name;
    rlt::hyperlux::datasets::glb::Dataset scenes{{}, rlt::resolve_training_scenes<config::N_TOTAL_SCENES>(device, arguments.empty() ? nullptr : arguments[0], dataset_name)};
    rlt::utils::extrack::Config<TI> extrack_config;
    rlt::utils::extrack::Paths extrack_paths;
    extrack_config.name = RL_TOOLS_HYPERDRONE_TARGET_NAME;
    extrack_config.population_variates = "actor";
    extrack_config.population_values = config::IMAGE_ACTOR ? "image" : "state";
    rlt::init(device, extrack_config, extrack_paths, seed);
    std::filesystem::create_directories(extrack_paths.seed);
    std::ofstream metrics(extrack_paths.seed / "metrics.jsonl");
    const std::string metric_prefix = std::string("hyperdrone/target_frame/kinematic/") + (config::IMAGE_ACTOR ? "image" : "state") + "/";
    metra::log_raw(metric_prefix + "scene_references", nlohmann::json(scenes.references).dump());
    metra::log(metric_prefix + "seed", (double)seed);
    std::cout << "Run: " << extrack_paths.seed.string() << std::endl;

    auto* environment_storage = new ENVIRONMENT{};
    ENVIRONMENT& env = *environment_storage;
    rlt::malloc(device_gpu, env);
    env.shared.annotation_cache.directory = rlt::hyperlux::datasets::annotations::default_cache_directory();
    for(TI world_i = 0; world_i < config::N_ACTIVE_SCENES; world_i++){
        env.worlds[world_i].parameters.agents[0].cameras[0].fov = config::CAMERA_FOV;
    }
    rlt::init(device_gpu, env, scenes);
    rlt::Tensor<typename BASE_WORLD::DRONE_PARAMETERS_SPEC> nominal;
    rlt::malloc(device, nominal);
    rlt::copy(device_gpu, device, env.worlds[0].drone_parameters, nominal);
    TI level = 0;
    apply_level(device_gpu, device, env, nominal, level);
    std::cout << "Loaded " << config::N_TOTAL_SCENES << " scenes in " << seconds() << " s" << std::endl;

    RNG rng;
    rlt::malloc(device, rng);
    rlt::init(device, rng, seed);
    RNG_GPU rng_gpu;
    rlt::malloc(device_gpu, rng_gpu);
    rlt::init(device_gpu, rng_gpu, seed);

    PPO_TYPE ppo_cpu, ppo;
    OPTIMIZER actor_optimizer_cpu, critic_optimizer_cpu, actor_optimizer, critic_optimizer;
    rlt::malloc(device, ppo_cpu);
    rlt::malloc(device, actor_optimizer_cpu);
    rlt::malloc(device, critic_optimizer_cpu);
    rlt::init(device, ppo_cpu, actor_optimizer_cpu, critic_optimizer_cpu, rng);
    rlt::malloc(device_gpu, ppo);
    rlt::malloc(device_gpu, actor_optimizer);
    rlt::malloc(device_gpu, critic_optimizer);
    rlt::copy(device, device_gpu, ppo_cpu, ppo);
    rlt::init(device_gpu, actor_optimizer);
    rlt::init(device_gpu, critic_optimizer);
    rlt::reset_optimizer_state(device_gpu, actor_optimizer, ppo.actor);
    rlt::reset_optimizer_state(device_gpu, critic_optimizer, ppo.critic);
    rlt::free(device, ppo_cpu);
    rlt::free(device, critic_optimizer_cpu);

    PPO_BUFFERS ppo_buffers;
    typename ACTOR_TYPE::template Buffer<true> actor_buffers;
    typename CRITIC_TYPE::template Buffer<true> critic_buffers;
    ROLLOUT_ACTOR_TYPE rollout_actor;
    typename ROLLOUT_ACTOR_TYPE::template Buffer<true> rollout_actor_buffers;
    on_policy_runner::ValueState<CRITIC_TYPE, DATASET_SPEC> value_state;
    on_policy_runner::ValueBuffer<CRITIC_TYPE, DATASET_SPEC> value_buffer;
    RUNNER runner;
    RUNNER_BUFFER runner_buffer;
    DATASET dataset;
    rlt::malloc(device_gpu, ppo_buffers);
    rlt::malloc(device_gpu, actor_buffers);
    rlt::malloc(device_gpu, critic_buffers);
    rlt::malloc(device_gpu, rollout_actor);
    rlt::malloc(device_gpu, rollout_actor_buffers);
    rlt::malloc(device_gpu, value_state);
    rlt::malloc(device_gpu, value_buffer);
    rlt::malloc(device_gpu, runner);
    rlt::malloc(device_gpu, runner_buffer);
    rlt::malloc(device_gpu, dataset);
    rlt::copy(device_gpu, device_gpu, ppo.actor, rollout_actor);
    CHECKPOINT_ACTOR_TYPE checkpoint_actor;
    rlt::malloc(device, checkpoint_actor);

    rlt::Matrix<rlt::matrix::Specification<T, TI, STEPS_TOTAL, 1>> rewards, terminated, truncated;
    rlt::Matrix<rlt::matrix::Specification<T, TI, DATASET_SPEC::STEPS_TOTAL_ALL, PRIVILEGED_DIM>> privileged;
    rlt::Matrix<rlt::matrix::Specification<T, TI, 1, ACTION_DIM>> log_std;
    rlt::malloc(device, rewards);
    rlt::malloc(device, terminated);
    rlt::malloc(device, truncated);
    rlt::malloc(device, privileged);
    rlt::malloc(device, log_std);
    rlt::Matrix<rlt::matrix::Specification<T, TI, STEPS_TOTAL, ACTION_DIM>> actions, actions_mean;
    rlt::malloc(device, actions);
    rlt::malloc(device, actions_mean);
    std::vector<T> episode_return(config::N_ENVIRONMENTS, 0);
    std::vector<TI> episode_length(config::N_ENVIRONMENTS, 0);
    TI window_episodes = 0, window_successes = 0;
    std::vector<double> success_rate_curve, level_curve, time_curve;
    double collect_seconds = 0, train_seconds = 0, video_seconds = 0;

    const auto latest_folder = rlt::get_latest_folder(device, extrack_paths);
    rlt::Tensor<rlt::tensor::Specification<T, TI, rlt::tensor::Shape<TI, config::N_ENVIRONMENTS, ACTOR_OBSERVATION::DIM>>> video_block;
    std::vector<unsigned char> video_frame;
    bool recording = output_videos;
    FILE* video_pipe = nullptr;
    std::filesystem::path video_path;
    TI video_step = 0, video_rollouts_left = 0;
    // a failing encoder disables recording instead of ending the run
    const auto previous_sigpipe_handler = std::signal(SIGPIPE, SIG_IGN);
    const auto close_video = [&](){
        const bool encoded = pclose(video_pipe) == 0;
        video_pipe = nullptr;
        if(encoded){
            rlt::link_latest_artifact(device, latest_folder, video_path, video_path.parent_path(), video_step);
        }
        else{
            std::cerr << "Video recording disabled after FFmpeg failed for " << video_path << std::endl;
            recording = false;
        }
    };
    const auto open_video = [&](const std::filesystem::path& path, TI step){
        video_path = path;
        video_step = step;
        std::filesystem::create_directories(video_path.parent_path());
        const std::string command = "ffmpeg -y -hide_banner -loglevel warning -f rawvideo -pixel_format rgb24 -video_size " + std::to_string(VIDEO_WIDTH) + "x" + std::to_string(VIDEO_HEIGHT) + " -framerate " + std::to_string(config::CONTROL_RATE) + " -i - -an -c:v libx264 -pix_fmt yuv420p -crf 23 -preset fast -movflags +faststart " + rlt::utils::extrack::detail::shell_quote(video_path.string());
        video_pipe = popen(command.c_str(), "w");
        video_rollouts_left = config::VIDEO_ROLLOUTS;
        if(video_pipe == nullptr){
            std::cerr << "Video recording disabled: failed to start FFmpeg for " << video_path << std::endl;
            recording = false;
        }
    };
    if(output_videos){
        rlt::malloc(device, video_block);
        video_frame.assign(VIDEO_WIDTH * VIDEO_HEIGHT * 3, 24);
    }

    for(TI iteration = 0; iteration < config::N_ITERATIONS; iteration++){
        // both GPU optimizers take the decaying learning rate from the host copy of their shared Adam parameters
        rlt::get_ref(device, actor_optimizer_cpu.parameters, (TI)0).alpha = config::ADAM_PARAMETERS::ALPHA * (T)(config::N_ITERATIONS - iteration) / (T)config::N_ITERATIONS;
        rlt::copy(device, device_gpu, actor_optimizer_cpu.parameters, actor_optimizer.parameters);
        rlt::copy(device, device_gpu, actor_optimizer_cpu.parameters, critic_optimizer.parameters);
        if(iteration % config::ROLLOUTS_PER_SCENE_SET == 0){
            if(iteration == 0){
                rlt::init(device_gpu, runner, env, rng_gpu);
            }
            else{
                for(TI world_i = 0; world_i < config::N_ACTIVE_SCENES; world_i++){
                    rlt::rotate_scene(device_gpu, env.worlds[world_i]);
                }
                rlt::reset(device_gpu, runner, env, rng_gpu);
            }
            std::fill(episode_return.begin(), episode_return.end(), (T)0);
            std::fill(episode_length.begin(), episode_length.end(), (TI)0);
        }
        auto phase_start = seconds();
        rlt::collect(device_gpu, dataset, runner, runner_buffer, env, rollout_actor, rollout_actor_buffers, ppo.critic, value_state, value_buffer, rng_gpu, typename PPO_SPEC::COLLECTION_MODE{});
        // the weight rises late, after the curriculum's first levels: at the late weight from the start the curriculum stalls
        smooth_rewards(device_gpu, device, dataset, actions, actions_mean, rewards, truncated, config::SMOOTHNESS_WEIGHT_FIRST + std::clamp(((T)iteration / (T)config::N_ITERATIONS - config::SMOOTHNESS_RAMP_START) / (config::SMOOTHNESS_RAMP_END - config::SMOOTHNESS_RAMP_START), (T)0, (T)1) * (config::SMOOTHNESS_WEIGHT_LAST - config::SMOOTHNESS_WEIGHT_FIRST));
        rlt::estimate_generalized_advantages(device_gpu, dataset, dataset.bootstrap_values, config::PPO_PARAMETERS{});
        cudaDeviceSynchronize();
        collect_seconds += seconds() - phase_start;
        if constexpr(config::IMAGE_ACTOR){
            phase_start = seconds();
            if(recording && video_pipe == nullptr && (iteration % config::VIDEO_INTERVAL == 0 || iteration + config::VIDEO_ROLLOUTS == config::N_ITERATIONS)){
                open_video(rlt::get_step_folder(device, extrack_config, extrack_paths, iteration * STEPS_TOTAL) / "video.mp4", iteration * STEPS_TOTAL);
            }
            if(video_pipe != nullptr){
                const bool written = write_video_rollout<ACTOR_OBSERVATION>(device_gpu, device, dataset, video_block, video_frame, video_pipe);
                if(!written || --video_rollouts_left == 0){
                    close_video();
                }
            }
            video_seconds += seconds() - phase_start;
        }
        phase_start = seconds();
        rlt::train(device_gpu, ppo, dataset, actor_optimizer, critic_optimizer, ppo_buffers, actor_buffers, critic_buffers, rng_gpu);
        // the smoothness reward moves each step's mean command only through PPO's clipped ratio, by about EPSILON_CLIP σ per update: below the floor its corrections stall and cost success
        {
            auto log_std_parameters = rlt::matrix_view(device_gpu, rlt::get_last_layer(ppo.actor).log_std.parameters);
            rlt::copy(device_gpu, device, log_std_parameters, log_std);
            for(TI action_i = 0; action_i < ACTION_DIM; action_i++){
                rlt::set(log_std, 0, action_i, std::max(rlt::get(log_std, 0, action_i), (T)std::log(config::MIN_ACTION_STD)));
            }
            rlt::copy(device, device_gpu, log_std, log_std_parameters);
        }
        rlt::copy(device_gpu, device_gpu, ppo.actor, rollout_actor);
        cudaDeviceSynchronize();
        train_seconds += seconds() - phase_start;

        // episodes finished in this rollout: a time-limit end within the thresholds is a success, judged at its last observed state (row-major [step, environment])
        rlt::copy(device_gpu, device, dataset.rewards, rewards);
        rlt::copy(device_gpu, device, dataset.terminated, terminated);
        rlt::copy(device_gpu, device, dataset.truncated, truncated);
        rlt::copy(device_gpu, device, rlt::matrix_view(device_gpu, dataset.all_observations_privileged), privileged);
        TI episodes = 0, successes = 0, terminations = 0, within_distance = 0, within_yaw = 0;
        T return_sum = 0, length_sum = 0, final_distance_sum = 0, final_yaw_sum = 0;
        for(TI row = 0; row < STEPS_TOTAL; row++){
            const TI env_i = row % config::N_ENVIRONMENTS;
            episode_return[env_i] += rlt::get(rewards, row, 0);
            episode_length[env_i]++;
            if(rlt::get(truncated, row, 0) > (T)0.5){
                const bool episode_terminated = rlt::get(terminated, row, 0) > (T)0.5;
                const T distance = target_distance(privileged, row);
                const T yaw = std::abs(target_yaw(privileged, row));
                episodes++;
                terminations += episode_terminated;
                successes += !episode_terminated && distance < config::SUCCESS_DISTANCE && yaw < config::SUCCESS_YAW;
                within_distance += !episode_terminated && distance < config::SUCCESS_DISTANCE;
                within_yaw += !episode_terminated && yaw < config::SUCCESS_YAW;
                return_sum += episode_return[env_i];
                length_sum += episode_length[env_i];
                final_distance_sum += distance;
                final_yaw_sum += yaw;
                episode_return[env_i] = 0;
                episode_length[env_i] = 0;
            }
        }
        window_episodes += episodes;
        window_successes += successes;
        T window_rate = -1;
        if(window_episodes >= config::CURRICULUM_WINDOW){
            window_rate = (T)window_successes / (T)window_episodes;
            if(window_rate > config::CURRICULUM_THRESHOLD && level + 1 < config::CURRICULUM_LEVELS){
                level++;
                apply_level(device_gpu, device, env, nominal, level);
            }
            window_episodes = 0;
            window_successes = 0;
        }
        rlt::copy(device_gpu, device, rlt::matrix_view(device_gpu, rlt::get_last_layer(ppo.actor).log_std.parameters), log_std);
        T action_std = 0;
        for(TI action_i = 0; action_i < ACTION_DIM; action_i++){
            action_std += std::exp(rlt::get(log_std, 0, action_i)) / ACTION_DIM;
        }

        const TI environment_steps = (iteration + 1) * STEPS_TOTAL;
        const double elapsed = seconds();
        const T success_rate = episodes > 0 ? (T)successes / (T)episodes : 0;
        const T normalizer = episodes > 0 ? (T)episodes : (T)1;
        success_rate_curve.push_back(success_rate);
        level_curve.push_back((double)level);
        time_curve.push_back(elapsed);
        std::ostringstream line;
        line << std::fixed << std::setprecision(4) << "{\"iteration\": " << iteration << ", \"environment_steps\": " << environment_steps << ", \"seconds\": " << elapsed << ", \"collect_seconds\": " << collect_seconds << ", \"train_seconds\": " << train_seconds
             << ", \"level\": " << level << ", \"episodes\": " << episodes << ", \"success_rate\": " << success_rate << ", \"window_success_rate\": " << window_rate << ", \"within_distance\": " << within_distance / normalizer << ", \"within_yaw\": " << within_yaw / normalizer << ", \"termination_rate\": " << terminations / normalizer
             << ", \"return\": " << return_sum / normalizer << ", \"episode_length\": " << length_sum / normalizer << ", \"final_distance\": " << final_distance_sum / normalizer << ", \"final_yaw\": " << final_yaw_sum / normalizer << ", \"action_std\": " << action_std << "}";
        metrics << line.str() << std::endl;
        std::cout << line.str() << std::endl;

        if((iteration + 1) % config::CHECKPOINT_INTERVAL == 0 || iteration + 1 == config::N_ITERATIONS){
            const auto step_folder = rlt::get_step_folder(device, extrack_config, extrack_paths, environment_steps);
            save_checkpoint(device_gpu, device, ppo, dataset, checkpoint_actor, rng, step_folder / "checkpoint.tar");
            rlt::link_latest_artifact(device, latest_folder, step_folder / "checkpoint.tar", step_folder, environment_steps);
        }
    }

    if(video_pipe != nullptr){
        close_video();
    }

    // evaluation: the mean actions (the rollout copy's standard deviation is collapsed) from the last level's starts on every scene set, one evaluation.jsonl row per episode; with --output-videos, the first episode of the first scene set goes to evaluation.mp4 next to the last checkpoint
    apply_level(device_gpu, device, env, nominal, config::CURRICULUM_LEVELS - 1);
    rlt::set_all(device_gpu, rlt::get_last_layer(rollout_actor).log_std.parameters, (T)-20);
    std::ofstream evaluation(extrack_paths.seed / "evaluation.jsonl");
    constexpr TI DISTANCE_BINS = 9;
    constexpr T DISTANCE_BIN_WIDTH = 0.1;
    TI evaluation_episodes[DISTANCE_BINS] = {}, evaluation_successes[DISTANCE_BINS] = {};
    // oscillation: the RMS second difference of the clamped command (normalized by the kinematic limits), which a step-to-step alternation doubles and a constant acceleration leaves at zero
    rlt::Matrix<rlt::matrix::Specification<T, TI, STEPS_TOTAL, ACTION_DIM>> commands;
    rlt::malloc(device, commands);
    T oscillation_sum = 0;
    TI oscillation_steps = 0;
    for(TI set_i = 0; set_i < config::N_TOTAL_SCENES / config::N_ACTIVE_SCENES; set_i++){
        for(TI world_i = 0; world_i < config::N_ACTIVE_SCENES; world_i++){
            rlt::rotate_scene(device_gpu, env.worlds[world_i]);
        }
        rlt::reset(device_gpu, runner, env, rng_gpu);
        std::vector<bool> episode_start(config::N_ENVIRONMENTS, true);
        std::vector<std::array<T, 4>> start(config::N_ENVIRONMENTS);
        std::vector<std::array<T, ACTION_DIM>> previous_command(config::N_ENVIRONMENTS), before_previous_command(config::N_ENVIRONMENTS);
        std::vector<T> episode_oscillation(config::N_ENVIRONMENTS);
        std::vector<TI> episode_steps(config::N_ENVIRONMENTS);
        for(TI rollout_i = 0; rollout_i < config::EVALUATION_ROLLOUTS; rollout_i++){
            rlt::collect(device_gpu, dataset, runner, runner_buffer, env, rollout_actor, rollout_actor_buffers, ppo.critic, value_state, value_buffer, rng_gpu, typename PPO_SPEC::COLLECTION_MODE{});
            rlt::copy(device_gpu, device, dataset.terminated, terminated);
            rlt::copy(device_gpu, device, dataset.truncated, truncated);
            rlt::copy(device_gpu, device, rlt::matrix_view(device_gpu, dataset.all_observations_privileged), privileged);
            rlt::copy(device_gpu, device, dataset.actions, commands);
            if constexpr(config::IMAGE_ACTOR){
                if(recording && set_i == 0 && rollout_i == 0){
                    open_video(rlt::get_step_folder(device, extrack_config, extrack_paths, config::N_ITERATIONS * STEPS_TOTAL) / "evaluation.mp4", config::N_ITERATIONS * STEPS_TOTAL);
                }
                if(video_pipe != nullptr){
                    const bool written = write_video_rollout<ACTOR_OBSERVATION>(device_gpu, device, dataset, video_block, video_frame, video_pipe);
                    if(!written || --video_rollouts_left == 0){
                        close_video();
                    }
                }
            }
            for(TI row = 0; row < STEPS_TOTAL; row++){
                const TI env_i = row % config::N_ENVIRONMENTS;
                if(episode_start[env_i]){
                    start[env_i] = {rlt::get(privileged, row, 0), rlt::get(privileged, row, 1), rlt::get(privileged, row, 2), target_yaw(privileged, row)};
                    previous_command[env_i] = {};
                    before_previous_command[env_i] = {};
                    episode_oscillation[env_i] = 0;
                    episode_steps[env_i] = 0;
                    episode_start[env_i] = false;
                }
                for(TI action_i = 0; action_i < ACTION_DIM; action_i++){
                    const T command = std::clamp(rlt::get(commands, row, action_i), (T)-1, (T)1);
                    const T second_difference = command - 2 * previous_command[env_i][action_i] + before_previous_command[env_i][action_i];
                    episode_oscillation[env_i] += second_difference * second_difference;
                    before_previous_command[env_i][action_i] = previous_command[env_i][action_i];
                    previous_command[env_i][action_i] = command;
                }
                episode_steps[env_i]++;
                if(rlt::get(truncated, row, 0) > (T)0.5){
                    const bool episode_terminated = rlt::get(terminated, row, 0) > (T)0.5;
                    const T distance = target_distance(privileged, row);
                    const T yaw = target_yaw(privileged, row);
                    const bool success = !episode_terminated && distance < config::SUCCESS_DISTANCE && std::abs(yaw) < config::SUCCESS_YAW;
                    const auto& [x, y, z, start_yaw] = start[env_i];
                    const TI bin = std::min((TI)(std::sqrt(x * x + y * y + z * z) / DISTANCE_BIN_WIDTH), DISTANCE_BINS - 1);
                    evaluation_episodes[bin]++;
                    evaluation_successes[bin] += success;
                    oscillation_sum += episode_oscillation[env_i];
                    oscillation_steps += episode_steps[env_i];
                    evaluation << "{\"x\": " << x << ", \"y\": " << y << ", \"z\": " << z << ", \"yaw\": " << start_yaw << ", \"success\": " << success << ", \"terminated\": " << episode_terminated << ", \"final_distance\": " << distance << ", \"final_yaw\": " << yaw << ", \"oscillation\": " << std::sqrt(episode_oscillation[env_i] / episode_steps[env_i]) << "}\n";
                    episode_start[env_i] = true;
                }
            }
        }
    }
    rlt::free(device, commands);
    std::signal(SIGPIPE, previous_sigpipe_handler);
    const double evaluation_oscillation = std::sqrt(oscillation_sum / oscillation_steps);
    TI evaluation_total = 0, evaluation_total_successes = 0;
    std::vector<double> evaluation_curve;
    std::ostringstream evaluation_bins;
    for(TI bin_i = 0; bin_i < DISTANCE_BINS; bin_i++){
        evaluation_total += evaluation_episodes[bin_i];
        evaluation_total_successes += evaluation_successes[bin_i];
        evaluation_curve.push_back(evaluation_episodes[bin_i] > 0 ? (double)evaluation_successes[bin_i] / evaluation_episodes[bin_i] : -1);
        evaluation_bins << std::fixed << std::setprecision(1) << " " << bin_i * DISTANCE_BIN_WIDTH << "-" << (bin_i + 1) * DISTANCE_BIN_WIDTH << " m: " << std::setprecision(2) << evaluation_curve.back() << " (" << evaluation_episodes[bin_i] << ")";
    }
    const double evaluation_success_rate = (double)evaluation_total_successes / evaluation_total;
    metrics << "{\"evaluation_episodes\": " << evaluation_total << ", \"evaluation_success_rate\": " << evaluation_success_rate << ", \"evaluation_success_rate_by_start_distance\": " << nlohmann::json(evaluation_curve).dump() << ", \"evaluation_oscillation\": " << evaluation_oscillation << "}" << std::endl;
    std::cout << "Evaluation from the last level's starts: success " << evaluation_success_rate << " over " << evaluation_total << " episodes, oscillation " << evaluation_oscillation << "; by start distance:" << evaluation_bins.str() << std::endl;
    const double total_seconds = seconds();
    metra::log(metric_prefix + "success_rate", success_rate_curve);
    metra::log(metric_prefix + "level", level_curve);
    metra::log(metric_prefix + "seconds", time_curve);
    metra::log(metric_prefix + "final_level", (double)level);
    metra::log(metric_prefix + "final_success_rate", success_rate_curve.back());
    metra::log(metric_prefix + "evaluation_success_rate", evaluation_success_rate);
    metra::log(metric_prefix + "evaluation_success_rate_by_start_distance", evaluation_curve);
    metra::log(metric_prefix + "evaluation_oscillation", evaluation_oscillation);
    metra::log(metric_prefix + "environment_steps_per_second", (double)(config::N_ITERATIONS * STEPS_TOTAL) / (collect_seconds + train_seconds));
    metra::log(metric_prefix + "wall_seconds", total_seconds);
    std::cout << "Finished in " << total_seconds << " s (collection " << collect_seconds << " s, training " << train_seconds << " s, videos " << video_seconds << " s): level " << level << " of " << config::CURRICULUM_LEVELS - 1 << ", success rate " << success_rate_curve.back() << std::endl;

    if(output_videos){
        rlt::free(device, video_block);
    }
    rlt::free(device, checkpoint_actor);
    rlt::free(device, actions_mean);
    rlt::free(device, actions);
    rlt::free(device, log_std);
    rlt::free(device, privileged);
    rlt::free(device, truncated);
    rlt::free(device, terminated);
    rlt::free(device, rewards);
    rlt::free(device_gpu, dataset);
    rlt::free(device_gpu, runner_buffer);
    rlt::free(device_gpu, runner);
    rlt::free(device_gpu, value_buffer);
    rlt::free(device_gpu, value_state);
    rlt::free(device_gpu, rollout_actor_buffers);
    rlt::free(device_gpu, rollout_actor);
    rlt::free(device_gpu, critic_buffers);
    rlt::free(device_gpu, actor_buffers);
    rlt::free(device_gpu, ppo_buffers);
    rlt::free(device_gpu, critic_optimizer);
    rlt::free(device_gpu, actor_optimizer);
    rlt::free(device, actor_optimizer_cpu);
    rlt::free(device_gpu, ppo);
    rlt::free(device_gpu, rng_gpu);
    rlt::free(device, rng);
    rlt::free(device, nominal);
    rlt::free(device_gpu, env);
    delete environment_storage;
    return 0;
}
