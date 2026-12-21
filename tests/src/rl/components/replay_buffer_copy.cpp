#include <rl_tools/operations/cpu.h>
#include <rl_tools/rl/components/replay_buffer/operations_generic.h>

#include <gtest/gtest.h>

namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools;

class ReplayBufferCopyTest : public ::testing::TestWithParam<unsigned int> {};

TEST_P(ReplayBufferCopyTest, ContinuedWritesKeepEpisodeBoundaries) {
    using DEVICE = rlt::devices::DefaultCPU;
    using SCALAR = float;
    using INDEX = DEVICE::index_t;
    using TYPE_POLICY = rlt::numeric_types::Policy<SCALAR>;
    using SPEC = rlt::rl::components::replay_buffer::Specification<TYPE_POLICY, INDEX, 2, 2, false, 1, 8>;
    using BUFFER = rlt::rl::components::ReplayBuffer<SPEC>;
    DEVICE device;
    BUFFER source, target;
    rlt::malloc(device, source);
    rlt::malloc(device, target);
    rlt::init(device, source);
    rlt::init(device, target);
    rlt::set_all(device, source.data, SCALAR(0));
    rlt::set_all(device, target.data, SCALAR(-1));
    rlt::set_all(device, source.episode_start, INDEX(0));
    rlt::set_all(device, target.episode_start, INDEX(0));

    rlt::Matrix<rlt::matrix::Specification<SCALAR, INDEX, 1, 2, false>> observation, next_observation;
    rlt::Matrix<rlt::matrix::Specification<SCALAR, INDEX, 1, 1, false>> action;
    auto append = [&](BUFFER& buffer, INDEX transition, bool truncated) {
        rlt::set_all(device, observation, static_cast<SCALAR>(transition));
        rlt::set_all(device, next_observation, static_cast<SCALAR>(transition + 1));
        rlt::set_all(device, action, SCALAR(0.5));
        rlt::add(device, buffer, transition, observation, observation, action,
                 static_cast<SCALAR>(transition), transition + 1, next_observation,
                 next_observation, false, truncated);
    };

    const INDEX transition_count = GetParam();
    for(INDEX transition = 0; transition < transition_count; transition++) {
        append(source, transition, transition == 2 || transition == 6);
    }
    EXPECT_NE(source.current_episode_start, INDEX(0));
    rlt::copy(device, device, source, target);
    EXPECT_EQ(target.position, source.position);
    EXPECT_EQ(target.full, source.full);
    EXPECT_EQ(target.current_episode_start, source.current_episode_start);
    EXPECT_EQ(rlt::abs_diff(device, source, target), SCALAR(0));

    for(INDEX offset = 0; offset < 3; offset++) {
        const INDEX insertion_position = source.position;
        const INDEX episode_start = source.current_episode_start;
        append(source, transition_count + offset, offset == 1);
        append(target, transition_count + offset, offset == 1);
        EXPECT_EQ(rlt::get(device, target.episode_start, insertion_position), episode_start);
        EXPECT_EQ(target.position, source.position);
        EXPECT_EQ(target.full, source.full);
        EXPECT_EQ(target.current_episode_start, source.current_episode_start);
        EXPECT_EQ(rlt::abs_diff(device, source, target), SCALAR(0));
        for(INDEX position = 0; position < SPEC::CAPACITY; position++) {
            EXPECT_EQ(rlt::get(device, target.episode_start, position),
                      rlt::get(device, source.episode_start, position));
        }
    }

    rlt::free(device, target);
    rlt::free(device, source);
}

INSTANTIATE_TEST_SUITE_P(PartialAndWrapped, ReplayBufferCopyTest, ::testing::Values(5u, 10u));
