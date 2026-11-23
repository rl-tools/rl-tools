#include "../../../../../version.h"
#include "../../../../../rl_tools.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_OPERATIONS_CPU_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_OPERATIONS_CPU_H

#include "drone_racing.h"
#include "operations_generic.h"
#include <rl_tools/hyperlux/operations_cpu_mux.h>
#include "../../../../../hyperlux/primitives/operations_cpu.h"
#include "../../operations_cpu.h"
#include <array>
#include <cmath>
#include <random>

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments::hyperdrone::tasks::drone_racing {
    template<typename T, typename DEVICE>
    Course<T> course(DEVICE& device, unsigned seed){
        std::mt19937 rng(seed);
        auto sample = [&](T lo, T hi){ return std::uniform_real_distribution<T>(lo, hi)(rng); };
        Course<T> result;
        for(unsigned i = 0; i < Track<T>::GATES; ++i){
            auto& g = result.gates[i];
            gate(device, i, g.x, g.y, g.z, g.nx, g.ny);
            const T roll = sample(-0.38, 0.38);
            g.roll_cos = std::cos(roll);
            g.roll_sin = std::sin(roll);
            g.half_width = sample(0.38, 0.47);
            g.half_height = sample(0.38, 0.47);
            g.rail = sample(0.07, 0.12);
        }
        return result;
    }

    struct Arenas {
        using Corpus = Arenas;
        std::vector<unsigned> references;
    };
}
namespace rl_tools {
    template<typename DEVICE, typename BASE>
    void init(DEVICE& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>& world, typename BASE::SharedContext& shared, const rl::environments::hyperdrone::tasks::drone_racing::Arenas& arenas, const rl::environments::hyperdrone::tasks::drone_racing::Arenas::Corpus& corpus, typename BASE::TI first, typename BASE::TI count, typename BASE::TI member){
        init(device, static_cast<BASE&>(world), shared, arenas, corpus, first, count, member);
        auto& render_device = get_rendering_device(device);
        world.courses.resize(count);
        for(typename BASE::TI i = 0; i < count; ++i){
            world.courses[i] = rl::environments::hyperdrone::tasks::drone_racing::course<typename BASE::T>(render_device, corpus.references[first+i]);
        }
    }

    template<typename DEVICE, typename BASE>
    void free(DEVICE& device, rl::environments::hyperdrone::tasks::drone_racing::World<BASE>& world){
        world.courses.clear();
        free(device, static_cast<BASE&>(world));
    }

    template<typename DEVICE>
    void enumerate(DEVICE&, const rl::environments::hyperdrone::tasks::drone_racing::Arenas& arenas, rl::environments::hyperdrone::tasks::drone_racing::Arenas::Corpus& corpus){
        corpus = arenas;
    }

    template<typename SHADING, bool RGB, typename DEVICE, typename T, typename MODE>
    bool load(DEVICE& device, const rl::environments::hyperdrone::tasks::drone_racing::Arenas&, const rl::environments::hyperdrone::tasks::drone_racing::Arenas::Corpus& corpus, size_t index, hyperlux::Bundle<T>& bundle, const Mode<MODE>&){
        namespace race = rl::environments::hyperdrone::tasks::drone_racing;
        const unsigned seed = corpus.references.at(index);
        std::mt19937 rng(seed);
        auto uniform = [&](float lo, float hi){
            return std::uniform_real_distribution<float>(lo, hi)(rng);
        };
        using Color = std::array<float, 3>;
        auto color = [&](float lo, float hi) -> Color {
            return {uniform(lo, hi), uniform(lo, hi), uniform(lo, hi)};
        };
        auto box = [&](float x, float y, float z, float dx, float dy, float dz, const Color& rgb){
            float size[3] = {dx, dy, dz};
            float transform[12] = {1,0,0,x, 0,1,0,y, 0,0,1,z};
            add(device, bundle.scene, make_box(device, size, rgb.data()), transform);
        };
        const float side = uniform(4.4f, 7);
        const float ceiling = uniform(3.0f, 4.4f);
        const Color floor = color(0.05f, 0.4f);
        box(0, 0, -0.1f, 2*side, 2*side, 0.2f, floor);
        bundle.scene.environment.mode = hyperlux::Scene::Environment::Mode::SOLID;
        if(seed%2 == 0){
            box(0, 0, ceiling, 2*side, 2*side, 0.2f, color(0.25f, 0.85f));
            for(int sign: {-1, 1}){
                box(sign*side, 0, ceiling/2, 0.1f, 2*side, ceiling, color(0.12f, 0.65f));
                box(0, sign*side, ceiling/2, 2*side, 0.1f, ceiling, color(0.12f, 0.65f));
            }
        }
        else{
            for(float& channel: bundle.scene.environment.horizon){
                channel = uniform(0.15f, 0.85f);
            }
        }
        const unsigned obstacles = std::uniform_int_distribution<unsigned>(6, 44)(rng);
        for(unsigned i = 0; i < obstacles; ++i){
            float a = uniform(0, 2 * math::PI<float>);
            float r = uniform(3.9f, side);
            float h = uniform(0.2f, ceiling);
            const auto paint = color(0.03f, 0.85f);
            const float width = uniform(0.2f, 0.75f), length = uniform(0.2f, 0.75f);
            box(r*std::cos(a), r*std::sin(a), h/2, width, length, h, paint);
        }
        const auto track = race::course<T>(device, seed);
        for(const auto& g: track.gates){
            const Color paint = color(0.04f, 0.98f);
            const Color trim = color(0.04f, 0.98f);
            const int bands = 1+2*(rng()%4);
            for(int rail = 0; rail < 4; ++rail){
                const bool vertical = rail < 2;
                const T sign = rail%2 ? 1 : -1;
                const T reach = vertical ? g.half_height + g.rail : g.half_width;
                for(int band = 0; band < bands; ++band){
                    const T along = reach*((2*band+1)/T(bands)-1);
                    const T u = vertical ? sign*(g.half_width+g.rail/2) : along;
                    const T v = vertical ? along : sign*(g.half_height+g.rail/2);
                    const T side = g.roll_cos*u - g.roll_sin*v;
                    const T height = g.roll_sin*u + g.roll_cos*v;
                    const float transform[12] = {g.nx,-g.ny*g.roll_cos,g.ny*g.roll_sin,g.x-g.ny*side, g.ny,g.nx*g.roll_cos,-g.nx*g.roll_sin,g.y+g.nx*side, 0,g.roll_sin,g.roll_cos,g.z+height};
                    const float size[3] = {g.rail, vertical ? g.rail : 2*reach/bands, vertical ? 2*reach/bands : g.rail};
                    add(device, bundle.scene, make_box(device, size, (band%2 ? trim : paint).data()), transform);
                }
            }
        }
        for(unsigned channel = 0; channel < 3; ++channel){
            bundle.scene.environment.ambient[channel] = uniform(0.18f, 0.65f);
        }
        hyperlux::SceneLight light{};
        light.type = 1;
        light.position[0] = uniform(-side, side);
        light.position[1] = uniform(-side, side);
        light.position[2] = ceiling - 0.3f;
        light.attenuation_constant = 1;
        light.attenuation_quadratic = 0.025f;
        for(float& component: light.color){
            component = uniform(1, 4);
        }
        bundle.scene.lights.push_back(light);
        if((seed/2)%2){
            const float tile = uniform(0.45f, 0.94f);
            const float shade = uniform(0.53f, 0.80f);
            const Color grout = {floor[0]*shade, floor[1]*shade, floor[2]*shade};
            for(float at = -side+tile; at < side; at += tile){
                box(at, 0, 0.004f, 0.025f, 2*side, 0.005f, grout);
                box(0, at, 0.008f, 2*side, 0.025f, 0.005f, grout);
            }
        }
        if((seed/4)%2){
            for(int sign: {-1, 1}){
                const float x = uniform(-2.f, 2.f), y = sign*uniform(3.2f, 3.6f), h = uniform(0.55f, 1.15f);
                const Color wood = color(0.15f, 0.70f);
                box(x, y, h, 2.1f, 0.85f, 0.09f, wood);
                for(int dx: {-1, 1}){
                    for(int dy: {-1, 1}){
                        box(x+dx*0.88f, y+dy*0.31f, h/2, 0.09f, 0.09f, h, wood);
                    }
                }
            }
        }
        bundle.metadata.center[2] = ceiling/2;
        bundle.metadata.half_extent[0] = bundle.metadata.half_extent[1] = side+0.1f;
        bundle.metadata.half_extent[2] = ceiling/2+0.2f;
        bundle.metadata.max_ray_length = 4*side;
        bundle.metadata.content_hash = "drone-racing-" + std::to_string(seed);
        return true;
    }
}
namespace rl_tools::rl::environments::hyperdrone::tasks::drone_racing {
    using rl_tools::init;
    using rl_tools::free;
    using rl_tools::enumerate;
    using rl_tools::load;
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
