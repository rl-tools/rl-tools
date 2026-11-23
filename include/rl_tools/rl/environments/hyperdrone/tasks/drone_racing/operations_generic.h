#include "../../../../../version.h"
#include "../../../../../rl_tools.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_OPERATIONS_GENERIC_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_DRONE_RACING_OPERATIONS_GENERIC_H

#include "types.h"
#include "../../../l2f/quaternion_helper.h"

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools::rl::environments::hyperdrone::tasks::drone_racing {
    template<typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T gate_x(unsigned gate){
        const T positions[Track<T>::GATES] = {T(-1.8), T(0.6), T(-0.6), T(1.8)};
        return positions[gate];
    }

    template<typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void gate(DEVICE&, unsigned index, T& x, T& y, T& z, T& nx, T& ny){
        x = gate_x<T>(index);
        y = 0;
        z = T(0.68);
        nx = 0;
        ny = index%2 ? 1 : -1;
    }

    template<typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void racing_line(DEVICE& device, unsigned target, T cosine, T sine, T& x, T& y, T& z, T& nx, T& ny){
        const T last = gate_x<T>((target+Track<T>::GATES-1)%Track<T>::GATES), next = gate_x<T>(target);
        const T half = (next-last)/2;
        const T depth = (target%2 ? -1 : 1)*Track<T>::DEPTH;
        x = (last+next)/2-half*cosine;
        y = depth*sine;
        z = T(0.68)+T(0.18)*sine;
        nx = half*sine;
        ny = depth*cosine;
        const T norm = math::sqrt(device.math, nx*nx + ny*ny);
        nx /= norm;
        ny /= norm;
    }

    template<typename DEVICE, typename STATE>
    RL_TOOLS_FUNCTION_PLACEMENT bool outside(DEVICE& device, const STATE& s){
        return s.missed || math::abs(device.math, s.position[0]) > 3.1 || math::abs(device.math, s.position[1]) > 2.4 || s.position[2] < 0.08 || s.position[2] > 2.1;
    }

    template<typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void local_offsets(const Gate<T>& g, const T p[3], T& u, T& v){
        const T horizontal = -g.ny*(p[0]-g.x) + g.nx*(p[1]-g.y);
        const T vertical = p[2]-g.z;
        u = g.roll_cos*horizontal + g.roll_sin*vertical;
        v = -g.roll_sin*horizontal + g.roll_cos*vertical;
    }

    template<typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT bool clip_slab(DEVICE& device, T a, T b, T half, T& enter, T& leave){
        if(a == b){
            return math::abs(device.math, a) <= half;
        }
        const T first = (-half-a)/(b-a), last = (half-a)/(b-a);
        enter = math::max(device.math, enter, math::min(device.math, first, last));
        leave = math::min(device.math, leave, math::max(device.math, first, last));
        return enter <= leave;
    }

    template<typename DEVICE, typename STATE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void advance_gates(DEVICE& device, const Course<T>& course, const STATE& s, STATE& n){
        n.passed = s.passed;
        n.target = s.target;
        n.missed = false;
        for(unsigned j = 0; j < Track<T>::GATES; ++j){
            const auto& g = course.gates[j];
            const T before = g.nx*(s.position[0]-g.x) + g.ny*(s.position[1]-g.y);
            const T after = g.nx*(n.position[0]-g.x) + g.ny*(n.position[1]-g.y);
            constexpr T radius = 0.08;
            const T depth = g.rail/2 + radius;
            if(math::min(device.math, before, after) > depth || math::max(device.math, before, after) < -depth){
                continue;
            }
            T u0, v0, u1, v1;
            local_offsets(g, s.position, u0, v0);
            local_offsets(g, n.position, u1, v1);
            T enter = 0, leave = 1;
            if(clip_slab(device, before, after, depth, enter, leave) && clip_slab(device, u0, u1, g.half_width+g.rail+radius, enter, leave) && clip_slab(device, v0, v1, g.half_height+g.rail+radius, enter, leave)){
                // The opening is convex. The clipped segment clears all four rails exactly when both endpoints clear them.
                const T endpoints[2] = {enter, leave};
                for(T t: endpoints){
                    if(math::abs(device.math, u0+t*(u1-u0)) >= g.half_width-radius || math::abs(device.math, v0+t*(v1-v0)) >= g.half_height-radius){
                        n.missed = true;
                    }
                }
            }
            if(j == s.target && before <= 0 && after > 0){
                const T t = before/(before-after);
                if(math::abs(device.math, u0+t*(u1-u0)) < g.half_width-radius && math::abs(device.math, v0+t*(v1-v0)) < g.half_height-radius){
                    ++n.passed;
                    n.target = (j+1)%Track<T>::GATES;
                }
                else{
                    n.missed = true;
                }
            }
        }
    }

    template<typename DEVICE, typename STATE>
    RL_TOOLS_FUNCTION_PLACEMENT auto race_reward(DEVICE& device, const STATE& s){
        using T = typename STATE::T;
        const T last = gate_x<T>((s.target+Track<T>::GATES-1)%Track<T>::GATES), next = gate_x<T>(s.target);
        const T cosine = (last+next-2*s.position[0])/(next-last);
        const T sine = math::max(device.math, T(0), (s.target%2 ? -1 : 1)*s.position[1]/Track<T>::DEPTH);
        const T phase = math::atan2(device.math, sine, cosine);
        T x,y,z,nx,ny;
        racing_line(device, s.target, math::cos(device.math, phase), math::sin(device.math, phase), x,y,z,nx,ny);
        const T dx = (s.position[0]-x), dy = (s.position[1]-y), dz = (s.position[2]-z);
        const T vx = s.linear_velocity[0]/Track<T>::SPEED_SCALE - nx;
        const T vy = s.linear_velocity[1]/Track<T>::SPEED_SCALE - ny;
        const auto& q = s.orientation;
        const T heading = nx*(1-2*(q[2]*q[2]+q[3]*q[3])) + ny*2*(q[1]*q[2]+q[0]*q[3]);
        T rates = 0;
        for(T w: s.angular_velocity){
            rates += w*w;
        }
        const T speed = nx*s.linear_velocity[0] + ny*s.linear_velocity[1];
        return T(0.3) + T(0.4)*heading + T(0.75)*speed - T(2.5)*(dx*dx+dy*dy+dz*dz) - T(0.4)*(vx*vx+vy*vy) - T(0.06)*s.linear_velocity[2]*s.linear_velocity[2] - T(0.006)*rates;
    }

    template<typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void integrate_imu(DEVICE& device, const InertialState<T>& s, const T previous_gyro[3], const T gyro[3], const T accelerometer[3], T dt, InertialState<T>& n){
        T dq[4] = {1, 0, 0, 0};
        for(unsigned axis = 0; axis < 3; ++axis){
            dq[axis+1] = (previous_gyro[axis] + gyro[axis]) * dt / 4;
        }
        l2f::quaternion_multiplication<DEVICE, T>(s.attitude, dq, n.attitude);
        T norm = 0;
        for(T q: n.attitude){
            norm += q*q;
        }
        for(T& q: n.attitude){
            q /= math::sqrt(device.math, norm);
        }
        T acceleration[3];
        l2f::rotate_vector_by_quaternion<DEVICE, T>(n.attitude, accelerometer, acceleration);
        acceleration[2] -= T(9.81);
        for(unsigned axis = 0; axis < 3; ++axis){
            n.velocity[axis] = (T(1)-dt*T(0.45))*s.velocity[axis] + dt*acceleration[axis];
            n.displacement[axis] = (T(1)-dt*T(0.3))*s.displacement[axis] + dt*n.velocity[axis];
        }
    }

    template<typename DEVICE, typename IMAGE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T sensor_feature(DEVICE& device, IMAGE, const float* frame, const InertialState<T>& imu, const T gyro[3], const T accelerometer[3], unsigned j){
        if(j < IMAGE::IMAGE){
            const unsigned u = (j/2 % IMAGE::WIDTH)*IMAGE::CELL;
            const unsigned v = (j/2 / IMAGE::WIDTH)*IMAGE::CELL;
            const unsigned width = IMAGE::CAM_WIDTH;
            float sum = 0;
            for(unsigned dy = 0; dy < IMAGE::CELL; ++dy){
                for(unsigned dx = 0; dx < IMAGE::CELL; ++dx){
                    unsigned a = (v+dy)*width+u+dx;
                    unsigned b = j%2 ? (v+dy+1 < IMAGE::CAM_HEIGHT ? a+width : a) : (u+dx+1 < width ? a+1 : a);
                    const float* left = frame+a*3;
                    const float* right = frame+b*3;
                    const float light_left = left[0]+left[1]+left[2];
                    const float light_right = right[0]+right[1]+right[2];
                    const float inv_left = 1/(0.02f+light_left), inv_right = 1/(0.02f+light_right);
                    float contrast = 0.2f*math::abs(device.math,light_left-light_right)/(0.1f+light_left+light_right);
                    for(unsigned ch = 0; ch < 3; ++ch){
                        contrast += math::abs(device.math,left[ch]*inv_left-right[ch]*inv_right);
                    }
                    sum += contrast;
                }
            }
            return sum/(IMAGE::CELL*IMAGE::CELL);
        }
        else{
            unsigned channel = j-IMAGE::IMAGE;
            if(channel < 3){
                return gyro[channel]*0.35f;
            }
            else if(channel < 6){
                return accelerometer[channel-3]*0.1f;
            }
            else if(channel >= 14){
                return imu.displacement[channel-14]*T(0.5);
            }
            else{
                T rotation[3][3];
                l2f::quaternion_to_rotation_matrix<DEVICE, T>(imu.attitude, rotation);
                if(channel >= 12){
                    return rotation[channel-12][0];
                }
                const unsigned axis = channel%3;
                return channel < 9 ? rotation[2][axis] : (rotation[0][axis]*imu.velocity[0] + rotation[1][axis]*imu.velocity[1] + rotation[2][axis]*imu.velocity[2])*0.25f;
            }
        }
    }
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
