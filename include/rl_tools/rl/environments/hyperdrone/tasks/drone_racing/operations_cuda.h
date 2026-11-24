#include "../../../../../version.h"
#include "../../../../../rl_tools.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_OPERATIONS_CUDA_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_OPERATIONS_CUDA_H

#include "operations_cpu.h"
#include "../../operations_cuda.h"

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments::hyperdrone::tasks::drone_racing {
    template<typename DEVICE, typename PARAMS, typename MASK, typename RNG>
    __global__ void start_grid(DEVICE device, PARAMS params, MASK mask, RNG rng, StartRange<typename PARAMS::T::T> starts){
        using T = typename PARAMS::T::T;
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= product(typename MASK::SHAPE{}) || !get(device, mask, i)){
            return;
        }
        auto& engine = get(rng.states, 0, i);
        auto& p = get_ref(device, params, i);
        for(auto& shift: p.scene_translation){
            shift = 0;
        }
        p.scene_yaw_cos = 1;
        p.scene_yaw_sin = 0;
        const T fraction = random::uniform_real_distribution(device.random, starts.minimum_fraction, starts.maximum_fraction, engine);
        const T angle = (1 - fraction)*math::PI<T>;
        T x,y,z,nx,ny;
        racing_line(device, 0, math::cos(device.math, angle), math::sin(device.math, angle), x,y,z,nx,ny);
        const T yaw = math::atan2(device.math, ny, nx) + random::uniform_real_distribution(device.random, T(-0.15), T(0.15), engine);
        const T side = random::uniform_real_distribution(device.random, T(-0.17), T(0.17), engine);
        auto& initial = p.agents[0].dynamics.mdp.init;
        initial.position[0] = x-side*ny;
        initial.position[1] = y+side*nx;
        initial.position[2] = z + random::uniform_real_distribution(device.random, T(-0.14), T(0.14), engine);
        initial.orientation[0] = math::cos(device.math, yaw/2);
        initial.orientation[1] = initial.orientation[2] = 0;
        initial.orientation[3] = math::sin(device.math, yaw/2);
    }

    template<typename DEVICE, typename SPEC, typename DYNAMICS, typename PARAMS, typename STATES, typename MASK, typename RNG>
    __global__ void start_state(DEVICE device, DYNAMICS dynamics, PARAMS params, STATES states, MASK mask, RNG rng){
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i < product(typename MASK::SHAPE{}) && get(device, mask, i)){
            auto& p = get_ref(device, params, i);
            auto& s = get_ref(device, states, i);
            _sample_dynamics_state<DEVICE, SPEC>(device, dynamics, p, s, get(rng.states, 0, i));
            s.target = 0;
            s.passed = 0;
            s.missed = false;
            s.inertial = {};
        }
    }

    template<typename DEVICE, typename STATES, typename NEXT_STATES>
    __global__ void crossing(DEVICE device, STATES states, NEXT_STATES next_states, typename STATES::T::T dt, Course<typename STATES::T::T> course){
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= product(typename STATES::SHAPE{})){
            return;
        }
        const auto& s = get_ref(device, states, i);
        auto& n = get_ref(device, next_states, i);
        integrate_imu(device, s.inertial, s.gyro, n.gyro, n.accelerometer, dt, n.inertial);
        advance_gates(device, course, s, n);
    }

    template<bool REWARD, typename DEVICE, typename STATES, typename OUT, typename PREVIOUS>
    __global__ void outcome(DEVICE device, STATES states, OUT output, PREVIOUS previous){
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i < product(typename STATES::SHAPE{})){
            const auto& s = get_ref(device, states, i);
            if constexpr(REWARD){
                set(device, output, race_reward(device, s) + 3*(s.passed != get_ref(device, previous, i).passed) - (outside(device, s) ? 8 : 0), i);
            }
            else{
                set(device, output, outside(device, s), i);
            }
        }
    }

    template<typename DEVICE, typename STATES, typename OBS>
    __global__ void critic_input(DEVICE device, STATES states, OBS output){
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i < product(typename STATES::SHAPE{})){
            const auto& s = get_ref(device, states, i);
            typename STATES::T::T rotation[3][3];
            l2f::quaternion_to_rotation_matrix<DEVICE, typename STATES::T::T>(s.orientation, rotation);
            for(unsigned k = 0; k < 3; ++k){
                set(device, output, s.position[k]/4, i, k);
                set(device, output, s.linear_velocity[k]/4, i, k+3);
                set(device, output, s.angular_velocity[k]/4, i, k+6);
                for(unsigned j = 0; j < 3; ++j){
                    set(device, output, rotation[k][j], i, 9+3*k+j);
                }
            }
            typename STATES::T::T x,y,z,nx,ny;
            gate(device, s.target, x,y,z,nx,ny);
            set(device, output, x/4, i, 18);
            set(device, output, y/4, i, 19);
            set(device, output, z/2, i, 20);
        }
    }

    template<typename WORLD, typename DEVICE, typename STATES, typename OBS>
    __global__ void actor_input(DEVICE device, const float* pixels, STATES states, OBS output){
        static_assert(WORLD::SPEC::HISTORY_LENGTH == 1);
        constexpr auto dim = WORLD::Observation::DIM;
        const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned i = k / dim, j = k % dim;
        if(i < WORLD::INSTANCES){
            using IMAGE = typename WORLD::Observation;
            const auto& s = get_ref(device, states, i);
            const auto value = sensor_feature(device, IMAGE{}, pixels+i*WORLD::FRAME_DIM, s.inertial, s.gyro, s.accelerometer, j);
            set(device, output, value, i, j);
        }
    }
}
namespace rl_tools {
    template<typename DS, typename BASE, typename P, typename M, typename RNG>
    void reset_parameters(devices::CUDA<DS>& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>& world, Tensor<P>& params, const Tensor<M>& mask, RNG& rng){
        reset_parameters(device, static_cast<BASE&>(world), params, mask, rng);
        devices::cuda::TAG<devices::CUDA<DS>, true> tag{};
        auto engines = rl::environments::hyperdrone::cuda::instance_rng(device, world, rng);
        rl::environments::hyperdrone::tasks::drone_racing::start_grid<<<(BASE::INSTANCES+63)/64,64,0,device.stream>>>(tag, params, mask, engines, world.starts);
        check_status(device);
    }

    template<typename DS, typename BASE, typename P, typename S, typename M, typename RNG>
    void reset_state(devices::CUDA<DS>& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>& world, Tensor<P>& params, Tensor<S>& states, const Tensor<M>& mask, RNG& rng){
        devices::cuda::TAG<devices::CUDA<DS>, true> tag{};
        auto engines = rl::environments::hyperdrone::cuda::instance_rng(device, world, rng);
        rl::environments::hyperdrone::tasks::drone_racing::start_state<decltype(tag), typename BASE::SPEC><<<(BASE::INSTANCES+63)/64,64,0,device.stream>>>(tag, world.dynamics, params, states, mask, engines);
        check_status(device);
    }

    template<typename DS, typename BASE, typename P, typename S, typename A, typename N, typename RNG>
    void step(devices::CUDA<DS>& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>& world, Tensor<P>& params, Tensor<S>& states, const Tensor<A>& actions, Tensor<N>& next, RNG& rng){
        step(device, static_cast<BASE&>(world), params, states, actions, next, rng);
        devices::cuda::TAG<devices::CUDA<DS>, true> tag{};
        rl::environments::hyperdrone::tasks::drone_racing::crossing<<<(BASE::INSTANCES+63)/64,64,0,device.stream>>>(tag, states, next, world.dynamics.parameters.integration.dt, world.courses.at(world.active_slot));
        check_status(device);
    }

    template<typename DS, typename BASE, typename P, typename S, typename A, typename N, typename R, typename RNG>
    void reward(devices::CUDA<DS>& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>&, Tensor<P>&, Tensor<S>& states, const Tensor<A>&, Tensor<N>& next, Tensor<R>& rewards, RNG&){
        devices::cuda::TAG<devices::CUDA<DS>, true> tag{};
        rl::environments::hyperdrone::tasks::drone_racing::outcome<true><<<(BASE::INSTANCES+63)/64,64,0,device.stream>>>(tag, next, rewards, states);
        check_status(device);
    }

    template<typename DS, typename BASE, typename P, typename S, typename R, typename RNG>
    void terminated(devices::CUDA<DS>& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>&, Tensor<P>&, Tensor<S>& states, Tensor<R>& flags, RNG&){
        devices::cuda::TAG<devices::CUDA<DS>, true> tag{};
        rl::environments::hyperdrone::tasks::drone_racing::outcome<false><<<(BASE::INSTANCES+63)/64,64,0,device.stream>>>(tag, states, flags, states);
        check_status(device);
    }

    template<typename DS, typename BASE, typename P, typename S, typename OBS, typename RNG>
    void observe(devices::CUDA<DS>& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>& world, Tensor<P>& params, Tensor<S>& states, typename rl::environments::hyperdrone::tasks::drone_racing::World<BASE>::Observation, Tensor<OBS>& output, RNG&){
        using WORLD = rl::environments::hyperdrone::tasks::drone_racing::World<BASE>;
        render(device, static_cast<BASE&>(world), params, states, world.render_reset);
        devices::cuda::TAG<devices::CUDA<DS>, true> tag{};
        constexpr auto size = WORLD::INSTANCES * WORLD::Observation::DIM;
        rl::environments::hyperdrone::tasks::drone_racing::actor_input<WORLD><<<(size+255)/256,256,0,device.stream>>>(tag, data(world.history), states, output);
        check_status(device);
    }

    template<typename DS, typename BASE, typename P, typename S, typename OBS, typename RNG>
    void observe(devices::CUDA<DS>& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>&, Tensor<P>&, Tensor<S>& states, typename rl::environments::hyperdrone::tasks::drone_racing::World<BASE>::ObservationPrivileged, Tensor<OBS>& output, RNG&){
        devices::cuda::TAG<devices::CUDA<DS>, true> tag{};
        rl::environments::hyperdrone::tasks::drone_racing::critic_input<<<(BASE::INSTANCES+63)/64,64,0,device.stream>>>(tag, states, output);
        check_status(device);
    }
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
