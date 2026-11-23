#define RL_TOOLS_OPERATIONS_CPU_MUX_INCLUDE_CUDA
#include <rl_tools/operations/cpu_mux.h>
#include <metra/metra.h>
#include <rl_tools/random/operations_generic_array.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_cuda.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn/layers/dense/operations_generic.h>
#include <rl_tools/nn/layers/dense/operations_cuda.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_cuda.h>
#include <rl_tools/nn/loss_functions/mse/operations_generic.h>
#include <rl_tools/nn/loss_functions/mse/operations_cuda.h>

#include <rl_tools/rl/environments/hyperdrone/presets.h>
#include <rl_tools/hyperlux/operations_cpu_mux.h>
#include <rl_tools/rl/environments/hyperdrone/tasks/drone_racing/operations_cuda.h>
#include <rl_tools/rl/components/on_policy_runner/operations_cpu_mux.h>
#include <rl_tools/rl/algorithms/ppo/operations_cuda.h>
#include <rl_tools/rl/algorithms/ppo/operations_generic.h>

#include <rl_tools/utils/extrack/operations_cpu.h>
#include <rl_tools/persist/backends/tar/operations_cpu.h>
#include <rl_tools/nn/layers/dense/persist.h>
#include <rl_tools/nn_models/mlp/persist.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/persist.h>
#include <rl_tools/nn_models/sequential/persist.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <iostream>
#include <string>
#include <vector>

namespace rlt = rl_tools;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU_SPEC = rlt::hyperlux::device::Specification<rlt::devices::DefaultCUDASpecification, DEVICE>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<DEVICE_GPU_SPEC>;

#include "config.h"
namespace race = rlt::rl::environments::hyperdrone::tasks::drone_racing;
namespace hd = rlt::rl::environments::hyperdrone;
using T = config::T;
using TI = config::TI;
using TYPE_POLICY = config::TYPE_POLICY;
using RNG = typename DEVICE::SPEC::RANDOM::ENGINE<>;
using RNG_GPU = typename DEVICE_GPU::SPEC::RANDOM::ENGINE<>;

struct WORLD_SPEC: hd::Specification<T, TI, config::Dynamics>{
    static constexpr TI N_CAMERA_AGENTS = 1;
    static constexpr TI INSTANCES_PER_WORLD = config::N_ENVIRONMENTS/config::WORLDS;
    static constexpr TI CAM_WIDTH = config::CAM_WIDTH, CAM_HEIGHT = config::CAM_HEIGHT;
    static constexpr T BRIGHTNESS_RANDOMIZATION_RANGE = 0.4f;
};
using TASK_WORLD = race::World<hd::World<WORLD_SPEC>>;
using ENVIRONMENT = rlt::rl::environments::HyperDrone<TASK_WORLD, config::WORLDS>;
using ACTOR_OBSERVATION = ENVIRONMENT::Observation;
static constexpr TI ACTION_DIM = ENVIRONMENT::ACTION_DIM;

namespace models = rlt::nn_models;
constexpr auto RELU = rlt::nn::activation_functions::ActivationFunction::RELU;
using ACTOR_HEAD = models::mlp_unconditional_stddev::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, ACTION_DIM, 3, config::ACTOR_HIDDEN_DIM, RELU, rlt::nn::activation_functions::IDENTITY>>;
using ACTOR_MODULE = models::sequential::Module<ACTOR_HEAD>;
using CRITIC_MODULE = models::sequential::Module<models::mlp::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, 1, 3, config::CRITIC_HIDDEN_DIM, RELU, rlt::nn::activation_functions::IDENTITY>>>;
template <typename OBSERVATION, TI BATCH>
using INPUT_SHAPE = rlt::tensor::Prepend<rlt::tensor::Prepend<typename OBSERVATION::SHAPE, BATCH>, 1>;
using CAPABILITY_ADAM = rlt::nn::capability::Gradient<rlt::nn::parameters::Adam, true>;
using CAPABILITY_FORWARD = rlt::nn::capability::Forward<true>;
using ACTOR_TYPE = models::sequential::Build<CAPABILITY_ADAM, ACTOR_MODULE, INPUT_SHAPE<ACTOR_OBSERVATION, config::BATCH_SIZE>>;
using CRITIC_TYPE = models::sequential::Build<CAPABILITY_ADAM, CRITIC_MODULE, INPUT_SHAPE<typename ENVIRONMENT::ObservationPrivileged, config::BATCH_SIZE>>;
static_assert(config::BATCH_SIZE == config::N_ENVIRONMENTS);
using EVALUATION_ACTOR_TYPE = typename ACTOR_TYPE::template CHANGE_CAPABILITY<CAPABILITY_FORWARD>::template CHANGE_BATCH_SIZE<TI, config::N_ENVIRONMENTS>;
using CHECKPOINT_ACTOR_TYPE = typename ACTOR_TYPE::template CHANGE_CAPABILITY<CAPABILITY_FORWARD>::template CHANGE_BATCH_SIZE<TI, config::N_EXAMPLES>;

using OPTIMIZER = rlt::nn::optimizers::Adam<rlt::nn::optimizers::adam::Specification<TYPE_POLICY, TI, config::ADAM_PARAMETERS, true>>;
using PPO_SPEC = rlt::rl::algorithms::ppo::Specification<TYPE_POLICY, TI, ENVIRONMENT, ACTOR_TYPE, CRITIC_TYPE, config::PPO_PARAMETERS>;
using PPO_TYPE = rlt::rl::algorithms::PPO<PPO_SPEC>;
using PPO_BUFFERS = rlt::rl::algorithms::ppo::Buffers<rlt::rl::algorithms::ppo::BufferSpecification<PPO_SPEC, true>>;
namespace on_policy_runner = rlt::rl::components::on_policy_runner;
using RUNNER_SPEC = on_policy_runner::Specification<TYPE_POLICY, ENVIRONMENT, typename ACTOR_TYPE::template State<true>, ACTOR_OBSERVATION, typename ENVIRONMENT::ObservationPrivileged, T, T, config::EPISODE_STEP_LIMIT, false, true, config::PPO_PARAMETERS::BOOTSTRAP_TRUNCATIONS>;
using RUNNER = rlt::rl::components::OnPolicyRunner<RUNNER_SPEC>;
using RUNNER_BUFFER = on_policy_runner::Buffer<RUNNER_SPEC>;
using DATASET_SPEC = on_policy_runner::DatasetSpecification<RUNNER_SPEC, config::ROLLOUT_STEPS, true>;
using DATASET = on_policy_runner::Dataset<DATASET_SPEC>;
static constexpr TI STEPS_TOTAL = DATASET_SPEC::STEPS_TOTAL;
using HOST_STATES = rlt::Tensor<rlt::tensor::Specification<TASK_WORLD::State, TI, rlt::tensor::Shape<TI, config::N_ENVIRONMENTS>>>;

void save_checkpoint(DEVICE_GPU& device_gpu, DEVICE& device, const PPO_TYPE& ppo, const DATASET& dataset, RNG& rng, const std::filesystem::path& path){
    using namespace rl_tools;
    using EXAMPLE_INPUT_SHAPE = INPUT_SHAPE<ACTOR_OBSERVATION, config::N_EXAMPLES>;
    rlt::Tensor<rlt::tensor::Specification<T, TI, rlt::tensor::Shape<TI, config::N_EXAMPLES, ACTOR_OBSERVATION::DIM>>> input;
    rlt::Tensor<rlt::tensor::Specification<T, TI, rlt::tensor::Shape<TI, 1, config::N_EXAMPLES, ACTION_DIM>>> output;
    CHECKPOINT_ACTOR_TYPE actor;
    malloc(device, actor);
    typename CHECKPOINT_ACTOR_TYPE::template Buffer<true> buffer;
    malloc(device, input);
    malloc(device, output);
    malloc(device, buffer);
    copy(device_gpu, device, ppo.actor, actor);
    auto examples = view_range(device_gpu, dataset.all_observations, (TI)0, rlt::tensor::ViewSpec<0, config::N_EXAMPLES>{});
    copy(device_gpu, device, examples, input);
    auto input_shaped = reshape_row_major(device, input, EXAMPLE_INPUT_SHAPE{});
    evaluate(device, actor, input_shaped, output, buffer, rng, rlt::Mode<rlt::mode::Evaluation<>>{});
    rlt::persist::backends::tar::Writer writer;
    rlt::persist::backends::tar::WriterGroup<rlt::persist::backends::tar::WriterGroupSpecification<TI, decltype(writer)>> root{"", &writer};
    auto actor_group = create_group(device, root, "actor");
    set_attribute(device, actor_group, "checkpoint_name", path.string().c_str());
    save(device, actor, actor_group);
    auto example_group = create_group(device, root, "example");
    auto inputs_group = create_group(device, example_group, "inputs");
    save(device, input_shaped, inputs_group, "0");
    auto outputs_group = create_group(device, example_group, "outputs");
    save(device, output, outputs_group, "0");
    finalize(device, writer);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(writer.buffer.data(), writer.buffer.size());
    file.close();
    free(device, actor);
    free(device, buffer);
    free(device, output);
    free(device, input);
}

void load_checkpoint(DEVICE_GPU& device_gpu, DEVICE& device, EVALUATION_ACTOR_TYPE& actor_gpu, const std::filesystem::path& path){
    using namespace rl_tools;
    std::ifstream file(path, std::ios::binary);
    if(!file){
        throw std::runtime_error("Cannot open checkpoint " + path.string());
    }
    const std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    rlt::persist::backends::tar::ReaderGroup<rlt::persist::backends::tar::ReaderGroupSpecification<TI>> root{"", bytes.data(), bytes.size()};
    auto group = get_group(device, root, "actor");
    CHECKPOINT_ACTOR_TYPE actor;
    malloc(device, actor);
    const bool loaded = load(device, actor, group);
    if(loaded){
        copy(device, device_gpu, actor, actor_gpu);
    }
    free(device, actor);
    if(!loaded){
        throw std::runtime_error("Invalid racing actor in " + path.string());
    }
}

double train_races(DEVICE_GPU& device_gpu, DEVICE& device, ENVIRONMENT& env, RUNNER& runner, RUNNER_BUFFER& runner_buffer, RNG& rng, RNG_GPU& rng_gpu, const std::filesystem::path& checkpoint, const std::chrono::steady_clock::time_point& start){
    using namespace rl_tools;
    const auto seconds = [&](){ return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(); };
    HOST_STATES host_states;
    malloc(device, host_states);
    PPO_TYPE ppo_cpu, ppo;
    OPTIMIZER actor_optimizer_cpu, critic_optimizer_cpu, actor_optimizer, critic_optimizer;
    malloc(device, ppo_cpu);
    malloc(device, actor_optimizer_cpu);
    malloc(device, critic_optimizer_cpu);
    init(device, ppo_cpu, actor_optimizer_cpu, critic_optimizer_cpu, rng);
    malloc(device_gpu, ppo);
    malloc(device_gpu, actor_optimizer);
    malloc(device_gpu, critic_optimizer);
    copy(device, device_gpu, ppo_cpu, ppo);
    init(device_gpu, actor_optimizer);
    init(device_gpu, critic_optimizer);
    reset_optimizer_state(device_gpu, actor_optimizer, ppo.actor);
    reset_optimizer_state(device_gpu, critic_optimizer, ppo.critic);
    free(device, ppo_cpu);
    free(device, critic_optimizer_cpu);

    PPO_BUFFERS ppo_buffers;
    typename ACTOR_TYPE::template Buffer<true> actor_buffers;
    typename CRITIC_TYPE::template Buffer<true> critic_buffers;
    on_policy_runner::ValueState<CRITIC_TYPE, DATASET_SPEC> value_state;
    on_policy_runner::ValueBuffer<CRITIC_TYPE, DATASET_SPEC> value_buffer;
    DATASET dataset;
    malloc(device_gpu, ppo_buffers);
    malloc(device_gpu, actor_buffers);
    malloc(device_gpu, critic_buffers);
    malloc(device_gpu, value_state);
    malloc(device_gpu, value_buffer);
    malloc(device_gpu, dataset);

    for(TI iteration = 0; iteration < config::ITERATIONS; ++iteration){
        if(iteration % config::ROLLOUTS_PER_SCENE == 0){
            for(auto& world: env.worlds){
                select_scene(device_gpu, world, (iteration/config::ROLLOUTS_PER_SCENE) % config::TRAIN_SLOTS);
            }
            reset(device_gpu, runner, env, rng_gpu);
        }
        get_ref(device, actor_optimizer_cpu.parameters, (TI)0).alpha = config::ADAM_PARAMETERS::ALPHA * (1 - 0.85f*iteration/config::ITERATIONS);
        copy(device, device_gpu, actor_optimizer_cpu.parameters, actor_optimizer.parameters);
        copy(device, device_gpu, actor_optimizer_cpu.parameters, critic_optimizer.parameters);
        collect(device_gpu, dataset, runner, runner_buffer, env, ppo.actor, actor_buffers, ppo.critic, value_state, value_buffer, rng_gpu, typename PPO_SPEC::COLLECTION_MODE{});
        estimate_generalized_advantages(device_gpu, dataset, dataset.bootstrap_values, config::PPO_PARAMETERS{});
        train(device_gpu, ppo, dataset, actor_optimizer, critic_optimizer, ppo_buffers, actor_buffers, critic_buffers, rng_gpu);
        if((iteration+1)%500 == 0){
            copy(device_gpu, device, runner.states, host_states);
            double gates = 0;
            for(TI i = 0; i < config::N_ENVIRONMENTS; ++i){
                gates += get_ref(device, host_states, i).passed;
            }
            std::cout << "Update " << iteration+1 << " mean gates in current episodes " << gates/config::N_ENVIRONMENTS << " elapsed " << seconds() << std::endl;
        }
    }
    const double training_seconds = seconds();
    save_checkpoint(device_gpu, device, ppo, dataset, rng, checkpoint);
    free(device_gpu, dataset);
    free(device_gpu, value_buffer);
    free(device_gpu, value_state);
    free(device_gpu, critic_buffers);
    free(device_gpu, actor_buffers);
    free(device_gpu, ppo_buffers);
    free(device_gpu, critic_optimizer);
    free(device_gpu, actor_optimizer);
    free(device, actor_optimizer_cpu);
    free(device_gpu, ppo);
    free(device, host_states);
    return training_seconds;
}

struct PoseSample {
    std::array<T, 7> pose;
    TI passed;
    bool missed;
};

void write_trajectory(std::ofstream& file, unsigned arena, TI instance, const std::vector<PoseSample>& trace){
    for(TI i = 0; i < trace.size(); ++i){
        file << arena << "," << i+1;
        for(T value: trace[i].pose){
            file << "," << value;
        }
        file << "," << trace[i].passed << "," << trace[i].missed << "," << instance << "\n";
    }
}

void evaluate_races(DEVICE_GPU& device_gpu, DEVICE& device, ENVIRONMENT& env, RUNNER& runner, RUNNER_BUFFER& runner_buffer, RNG_GPU& rng_gpu, TI first_test_slot, unsigned test_first, const std::filesystem::path& checkpoint, const std::filesystem::path& destination, std::ofstream& metrics){
    using namespace rl_tools;
    EVALUATION_ACTOR_TYPE actor;
    typename EVALUATION_ACTOR_TYPE::template Buffer<true> actor_buffer;
    malloc(device_gpu, actor);
    malloc(device_gpu, actor_buffer);
    load_checkpoint(device_gpu, device, actor, checkpoint);
    HOST_STATES host_states;
    malloc(device, host_states);
    using OBS = rlt::Tensor<rlt::tensor::Specification<T,TI,rlt::tensor::Shape<TI,config::N_ENVIRONMENTS,ACTOR_OBSERVATION::DIM>>>;
    rlt::Tensor<rlt::tensor::Specification<T, TI, rlt::tensor::Shape<TI, config::N_ENVIRONMENTS, ACTOR_OBSERVATION::IMAGE>>> first_images;
    malloc(device_gpu, first_images);
    OBS observations;
    malloc(device_gpu, observations);
    std::ofstream trajectories(destination / "trajectories.csv");
    trajectories.exceptions(std::ios::badbit | std::ios::failbit);
    trajectories << "arena,step,x,y,z,qw,qx,qy,qz,passed,missed,instance\n";
    for(auto& world: env.worlds){
        world.starts = {0.65f, 0.65f};
    }
    enum class Camera { Live, Frozen, Blank };
    for(Camera camera: {Camera::Live, Camera::Frozen, Camera::Blank}){
        const char* camera_name = camera == Camera::Live ? "live" : camera == Camera::Frozen ? "frozen" : "blank";
        TI total_laps = 0, total_two_laps = 0, total_eight_laps = 0;
        double total_lap_seconds = 0;
        for(TI scene = 0; scene < config::TEST_SLOTS; ++scene){
            init(device_gpu, rng_gpu, 9891+scene);
            for(auto& world: env.worlds){
                select_scene(device_gpu, world, first_test_slot+scene);
            }
            reset(device_gpu, runner, env, rng_gpu);
            std::vector<std::vector<PoseSample>> traces(config::N_ENVIRONMENTS);
            std::vector<bool> done(config::N_ENVIRONMENTS);
            std::vector<TI> passed(config::N_ENVIRONMENTS);
            std::array<TI, config::WORLDS> successes{}, two_laps{}, eight_laps{};
            std::array<double, config::WORLDS> lap_seconds{};
            TI finished = 0;
            std::vector<TI> start_step(config::N_ENVIRONMENTS);
            for(TI t = 1; t <= config::EPISODE_STEP_LIMIT && finished < config::N_ENVIRONMENTS; ++t){
                observe(device_gpu, env, runner.env_parameters, runner.states, ACTOR_OBSERVATION{}, observations, rng_gpu);
                if(camera != Camera::Live){
                    auto image = view_range(device_gpu, observations, TI(0), rlt::tensor::ViewSpec<1, ACTOR_OBSERVATION::IMAGE>{});
                    if(camera == Camera::Blank){
                        set_all(device_gpu, image, T(0));
                    }
                    else if(t == 1){
                        copy(device_gpu, device_gpu, image, first_images);
                    }
                    else{
                        copy(device_gpu, device_gpu, first_images, image);
                    }
                }
                auto inputs = reshape_row_major(device_gpu, observations, typename EVALUATION_ACTOR_TYPE::INPUT_SHAPE{});
                auto actions = reshape_row_major(device_gpu, runner_buffer.actions, typename EVALUATION_ACTOR_TYPE::OUTPUT_SHAPE{});
                evaluate(device_gpu, actor, inputs, actions, actor_buffer, rng_gpu, rlt::Mode<rlt::mode::Evaluation<>>{});
                step(device_gpu, env, runner.env_parameters, runner.states, runner_buffer.actions, runner_buffer.next_states, rng_gpu);
                copy(device_gpu, device, runner_buffer.next_states, host_states);
                for(TI i = 0; i < config::N_ENVIRONMENTS; ++i){
                    if(done[i]){
                        continue;
                    }
                    const auto& s = get_ref(device, host_states, i);
                    const TI w = i/TASK_WORLD::INSTANCES;
                    if(camera == Camera::Live){
                        traces[i].push_back({{s.position[0], s.position[1], s.position[2], s.orientation[0], s.orientation[1], s.orientation[2], s.orientation[3]}, s.passed, s.missed});
                    }
                    if(s.passed == 1 && !passed[i]){
                        start_step[i] = t;
                    }
                    constexpr TI gates_per_lap = race::Track<T>::GATES;
                    const bool crashed = race::outside(device, s);
                    if(s.passed > passed[i] && !crashed){
                        if(s.passed == 1+gates_per_lap){
                            ++successes[w];
                            lap_seconds[w] += (t-start_step[i])*config::Dynamics::PARAMETER_VALUES.integration.dt;
                        }
                        if(s.passed == 1+2*gates_per_lap){
                            ++two_laps[w];
                        }
                        if(s.passed == 1+8*gates_per_lap){
                            ++eight_laps[w];
                        }
                    }
                    if(!crashed){
                        passed[i] = s.passed;
                    }
                    if(crashed || s.passed == 1+8*gates_per_lap){
                        done[i] = true;
                        ++finished;
                    }
                }
                copy(device_gpu, device_gpu, runner_buffer.next_states, runner.states);
                terminated(device_gpu, env, runner.env_parameters, runner.states, runner.reset, rng_gpu);
                sample_initial_parameters(device_gpu, env, runner.env_parameters, runner.reset, rng_gpu);
                sample_initial_state(device_gpu, env, runner.env_parameters, runner.states, runner.reset, rng_gpu);
            }
            for(TI w = 0; w < config::WORLDS; ++w){
                TI best = w*TASK_WORLD::INSTANCES;
                double gates = 0;
                for(TI i = w*TASK_WORLD::INSTANCES; i < (w+1)*TASK_WORLD::INSTANCES; ++i){
                    gates += passed[i];
                    if(passed[i] > passed[best]){
                        best = i;
                    }
                }
                if(camera == Camera::Live){
                    write_trajectory(trajectories, test_first+w*config::TEST_SLOTS+scene, best%TASK_WORLD::INSTANCES, traces[best]);
                }
                nlohmann::json result{{"arena",test_first+w*config::TEST_SLOTS+scene},{"camera",camera_name},{"episodes",TASK_WORLD::INSTANCES},{"laps",successes[w]},{"two_laps",two_laps[w]},{"eight_laps",eight_laps[w]},{"mean_gates",gates/TASK_WORLD::INSTANCES},{"lap_seconds",successes[w] ? lap_seconds[w]/successes[w] : 0}};
                total_laps += successes[w];
                total_two_laps += two_laps[w];
                total_eight_laps += eight_laps[w];
                total_lap_seconds += lap_seconds[w];
                metrics << result << std::endl;
                std::cout << result << std::endl;
            }
        }
        constexpr TI episodes = config::N_ENVIRONMENTS*config::TEST_SLOTS;
        const nlohmann::json summary{{"camera",camera_name},{"episodes",episodes},{"one_lap",total_laps},{"two_laps",total_two_laps},{"eight_laps",total_eight_laps},{"mean_first_lap_seconds",total_laps ? total_lap_seconds/total_laps : 0}};
        metrics << summary << std::endl;
        std::cout << summary << std::endl;
        const std::string prefix = std::string("hyperdrone/drone-racing/")+camera_name+"/";
        metra::log(prefix+"lap-rate", double(total_laps)/episodes);
        metra::log(prefix+"two-lap-rate", double(total_two_laps)/episodes);
        metra::log(prefix+"eight-lap-rate", double(total_eight_laps)/episodes);
        if(total_laps){
            metra::log(prefix+"mean-lap-seconds", total_lap_seconds/total_laps);
        }
    }
    free(device_gpu, observations);
    free(device_gpu, first_images);
    free(device, host_states);
    free(device_gpu, actor_buffer);
    free(device_gpu, actor);
}

int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc > 3){
        std::cerr << "Usage: " << argv[0] << " [seed [checkpoint.tar]]\n";
        return 2;
    }
    const TI seed = argc > 1 ? std::stoul(argv[1]) : 1;
    const auto start = std::chrono::steady_clock::now();
    DEVICE_GPU device_gpu;
    auto& device = device_gpu.rendering;
    init(device);
    init(device_gpu);
    device.logger.verbosity = rlt::devices::logging::Verbosity::warning;
    rlt::utils::extrack::Config<TI> extrack_config;
    rlt::utils::extrack::Paths extrack_paths;
    extrack_config.name = argc == 3 ? "drone-racing-eval" : "drone-racing";
    extrack_config.population_variates = "actor";
    extrack_config.population_values = "chromatic-contrast";
    init(device, extrack_config, extrack_paths, seed);
    std::filesystem::create_directories(extrack_paths.seed);
    std::ofstream metrics(extrack_paths.seed / "metrics.jsonl");
    metrics.exceptions(std::ios::badbit | std::ios::failbit);
    std::cout << "Run " << extrack_paths.seed << std::endl;
    auto environment_storage = std::make_unique<ENVIRONMENT>();
    auto& env = *environment_storage;
    malloc(device_gpu, env);
    const unsigned test_first = config::TEST_FIRST + seed*config::WORLDS*config::TEST_SLOTS;
    const TI train_slots = argc == 3 ? 0 : config::TRAIN_SLOTS;
    race::Arenas arenas;
    for(TI w = 0; w < config::WORLDS; ++w){
        env.worlds[w].parameters.agents[0].cameras[0].fov = 100;
        for(TI slot = 0; slot < train_slots; ++slot){
            arenas.references.push_back(config::TRAIN_FIRST + slot*config::WORLDS+w);
        }
        for(TI slot = 0; slot < config::TEST_SLOTS; ++slot){
            arenas.references.push_back(test_first + w*config::TEST_SLOTS+slot);
        }
    }
    init(device_gpu, env, arenas);
    RNG rng;
    malloc(device, rng);
    init(device, rng, seed);
    RNG_GPU rng_gpu;
    malloc(device_gpu, rng_gpu);
    init(device_gpu, rng_gpu, seed);

    RUNNER runner;
    RUNNER_BUFFER runner_buffer;
    malloc(device_gpu, runner);
    malloc(device_gpu, runner_buffer);
    init(device_gpu, runner, env, rng_gpu);
    std::filesystem::path checkpoint;
    if(argc == 3){
        checkpoint = argv[2];
        metrics << nlohmann::json{{"checkpoint", std::filesystem::absolute(checkpoint).string()}, {"evaluation_seed", seed}} << std::endl;
    }
    else{
        constexpr TI steps = config::ITERATIONS*STEPS_TOTAL;
        checkpoint = get_step_folder(device, extrack_config, extrack_paths, steps)/"checkpoint.tar";
        const double training_seconds = train_races(device_gpu, device, env, runner, runner_buffer, rng, rng_gpu, checkpoint, start);
        metra::log("hyperdrone/drone-racing/train-seconds", training_seconds);
        const nlohmann::json result{{"training_seconds", training_seconds},{"steps", steps},{"seed", seed}};
        metrics << result << std::endl;
        std::cout << result << std::endl;
    }
    evaluate_races(device_gpu, device, env, runner, runner_buffer, rng_gpu, train_slots, test_first, checkpoint, extrack_paths.seed, metrics);
    free(device_gpu, runner_buffer);
    free(device_gpu, runner);
    free(device_gpu, rng_gpu);
    free(device, rng);
    free(device_gpu, env);
}
