#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/rl/environments/hyperdrone/tasks/drone_racing/operations_generic.h>
#include <gtest/gtest.h>
#include <cmath>

namespace race = rl_tools::rl::environments::hyperdrone::tasks::drone_racing;
using Device = rl_tools::devices::DEVICE_FACTORY<>;

TEST(DroneRacing, SweptGateAndRaceOrder){
    Device device;
    race::Course<float> course{};
    for(auto& gate: course.gates){
        gate = {40, 0, 0, 1, 0, 1, 0, 1, 1, 0.2f};
    }
    course.gates[0].x = 0;
    struct State {
        float position[3];
        unsigned target, passed;
        bool missed;
    };
    State before{{-1, 0, 0}, 0, 12, false}, after{{1, 0, 0}, 0, 0, false};
    race::advance_gates(device, course, before, after);
    EXPECT_FALSE(after.missed);
    EXPECT_EQ(after.target, 1u);
    EXPECT_EQ(after.passed, 13u);

    before.target = 1;
    race::advance_gates(device, course, before, after);
    EXPECT_FALSE(after.missed);
    EXPECT_EQ(after.passed, 12u);

    before.target = 0;
    before.position[1] = after.position[1] = 0.97f;
    race::advance_gates(device, course, before, after);
    EXPECT_TRUE(after.missed);
    EXPECT_EQ(after.passed, 12u);

    before.position[0] = after.position[0] = 0.14f;
    before.position[1] = 2;
    after.position[1] = 0;
    race::advance_gates(device, course, before, after);
    EXPECT_TRUE(after.missed);

    before.position[0] = 1;
    after.position[0] = -1;
    before.position[1] = 0;
    race::advance_gates(device, course, before, after);
    EXPECT_FALSE(after.missed);
    EXPECT_EQ(after.passed, 12u);
}

TEST(DroneRacing, RacingLineCrossesTheOrderedRow){
    Device device;
    constexpr unsigned gates = race::Track<float>::GATES;
    for(unsigned target = 0; target < gates; ++target){
        float x, y, z, nx, ny;
        float gx, gy, gz, gnx, gny;
        race::gate(device, target, gx, gy, gz, gnx, gny);
        race::racing_line(device, target, -1.f, 0.f, x, y, z, nx, ny);
        EXPECT_FLOAT_EQ(x, gx);
        EXPECT_FLOAT_EQ(y, gy);
        EXPECT_FLOAT_EQ(z, gz);
        EXPECT_FLOAT_EQ(ny, gny);
        race::racing_line(device, (target+1)%gates, 1.f, 0.f, x, y, z, nx, ny);
        EXPECT_FLOAT_EQ(x, gx);
        EXPECT_FLOAT_EQ(y, gy);
        EXPECT_FLOAT_EQ(z, gz);
        EXPECT_FLOAT_EQ(ny, gny);
    }
}

TEST(DroneRacing, CameraAndImuFeatures){
    Device device;
    using Frame = race::CameraIMU<unsigned, 6, 3>;
    float rgb[6*3*3] = {};
    const float gyro[3] = {}, accel[3] = {0, 0, 9.81f};
    race::InertialState<float> old_state, state;
    race::integrate_imu(device, old_state, gyro, gyro, accel, 0.04f, state);
    for(float v: state.velocity){
        EXPECT_FLOAT_EQ(v, 0);
    }
    for(unsigned y = 0; y < 3; ++y){
        for(unsigned x = 3; x < 6; ++x){
            rgb[(y*6+x)*3] = 1;
        }
    }
    EXPECT_NEAR(race::sensor_feature(device, Frame{}, rgb, state, gyro, accel, 0), (1.0f/1.02f+0.2f/1.1f)/3, 1e-6f);
    EXPECT_FLOAT_EQ(race::sensor_feature(device, Frame{}, rgb, state, gyro, accel, 1), 0);
    EXPECT_FLOAT_EQ(race::sensor_feature(device, Frame{}, rgb, state, gyro, accel, Frame::IMAGE+8), 1);
    EXPECT_FLOAT_EQ(race::sensor_feature(device, Frame{}, rgb, state, gyro, accel, Frame::IMAGE+11), 0);
}

TEST(DroneRacing, ImuHeadingAndDisplacementFromSamples){
    Device device;
    using Frame = race::CameraIMU<unsigned, 3, 3>;
    const float gyro[] = {0, 0, 2}, acceleration[] = {1, 0, 9.81f};
    const float rgb[27] = {};
    race::InertialState<float> start, after;
    race::integrate_imu(device, start, gyro, gyro, acceleration, 0.04f, after);
    const float angle = 2*std::atan(0.04f);
    EXPECT_NEAR(race::sensor_feature(device, Frame{}, rgb, after, gyro, acceleration, Frame::IMAGE+12), std::cos(angle), 1e-6f);
    EXPECT_NEAR(race::sensor_feature(device, Frame{}, rgb, after, gyro, acceleration, Frame::IMAGE+13), std::sin(angle), 1e-6f);
    EXPECT_NEAR(race::sensor_feature(device, Frame{}, rgb, after, gyro, acceleration, Frame::IMAGE+14), 0.5f*0.04f*0.04f*std::cos(angle), 1e-7f);
}

TEST(DroneRacing, EqualBrightnessGatePaintAndFloorShading){
    Device device;
    using Frame = race::CameraIMU<unsigned, 6, 3>;
    const float zeros[3] = {};
    race::InertialState<float> imu;
    float rgb[6*3*3] = {};
    for(unsigned i = 0; i < 6*3; ++i){
        rgb[3*i] = i%6 < 3 ? 0.4f : 0.2f;
    }
    const float shade = race::sensor_feature(device, Frame{}, rgb, imu, zeros, zeros, 0);
    for(unsigned i = 0; i < 6*3; ++i){
        if(i%6 >= 3){
            rgb[3*i] = 0;
            rgb[3*i+1] = 0.4f;
        }
    }
    const float paint = race::sensor_feature(device, Frame{}, rgb, imu, zeros, zeros, 0);
    EXPECT_GT(shade, 0);
    EXPECT_GT(paint, 10*shade);
}
