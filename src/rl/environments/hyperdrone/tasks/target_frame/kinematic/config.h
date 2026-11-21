#pragma once

// the kinematic target-frame baseline: level velocity-commanded flight back to the pose a target frame was rendered from. RL_TOOLS_HYPERDRONE_KINEMATIC_STATE selects the state profile, whose actor sees the privileged pose instead of the images (no rendering)
namespace rl_tools::rl::environments::hyperdrone::tasks::target_frame::kinematic{
    using T = float;
    using TYPE_POLICY = numeric_types::Policy<float>;
    using TI = typename ::DEVICE::index_t;
    namespace l2f = rl::environments::l2f;
    namespace obs = l2f::observation;

#ifdef RL_TOOLS_HYPERDRONE_KINEMATIC_STATE
    static constexpr bool IMAGE_ACTOR = false;
#else
    static constexpr bool IMAGE_ACTOR = true;
#endif

    static constexpr TI CONTROL_RATE = 20; // Hz: the kinematic body integrates exactly at any rate
    static constexpr TI EPISODE_SECONDS = 6;
    static constexpr TI EPISODE_STEP_LIMIT = CONTROL_RATE * EPISODE_SECONDS;
    static constexpr T CAMERA_FOV = 79.6; // degrees, as the on-policy trainer
    static constexpr TI CAM_WIDTH = 80;
    static constexpr TI CAM_HEIGHT = 50;

    // success: a time-limit episode whose last observed state is within these of the target. The web game's 10 cm / 5° are a translation of 2-3 pixels at 80x50 and gate the curriculum on precision instead of homing
    static constexpr T SUCCESS_DISTANCE = 0.20; // m
    static constexpr T SUCCESS_YAW = 10.0 / 180.0 * math::PI<T>;
    // curriculum: level l of LEVELS interpolates the start offsets, and a block of at least WINDOW finished episodes with a success rate above THRESHOLD advances it
    static constexpr TI CURRICULUM_LEVELS = 9;
    static constexpr T MAX_POSITION_OFFSET_FIRST = 0.1; // m per axis
    static constexpr T MAX_POSITION_OFFSET_LAST = 0.5; // stays within the 1 m clearance around the target
    static constexpr T MAX_YAW_OFFSET_FIRST = 15.0 / 180.0 * math::PI<T>;
    static constexpr T MAX_YAW_OFFSET_LAST = 45.0 / 180.0 * math::PI<T>; // the target keeps sharing at least ~35° of the 80° view
    static constexpr T CURRICULUM_THRESHOLD = 0.75; // the smoothness term lowers the success under exploration noise, at 0.8 the curriculum stalls a level earlier
    static constexpr TI CURRICULUM_WINDOW = 512;

    using REWARD_FUNCTION = l2f::parameters::reward_functions::Squared<T>;
    // constant - (position * |p| + orientation * yaw cost + d_action * |Δa|^2), -10 on leaving the box: positive inside it, so ending an episode early never pays
    static constexpr REWARD_FUNCTION reward_function = {
        false, // non_negative
        1.0,   // scale
        2.0,   // constant
        -10.0, // termination_penalty
        2.0,   // position
        0.0,   // position_clip
        0.5,   // orientation
        0.0,   // linear_velocity
        0.0,   // angular_velocity
        0.0,   // linear_acceleration
        0.0,   // angular_acceleration
        {0.0, 0.0, 0.0, 0.0}, // action: Squared measures it against the hover throttle, meaningless for velocity commands
        {0.05, 0.05, 0.05, 0.05}, // d_action
        0.0    // position_error_integral
    };
    // smoothness (see smooth_rewards in training.cu): without it the mean command dithers near the control rate to hold the target. The weight ramps linearly from FIRST to LAST between these fractions of the run
    static constexpr T SMOOTHNESS_WEIGHT_FIRST = 10;
    static constexpr T SMOOTHNESS_WEIGHT_LAST = 30;
    static constexpr T SMOOTHNESS_RAMP_START = 0.3;
    static constexpr T SMOOTHNESS_RAMP_END = 0.6;
    static constexpr T MIN_ACTION_STD = 0.08; // the trainer clamps the actor's exploration noise from below, see training.cu

    struct DynamicsStaticParameters{
        static constexpr TI EPISODE_STEP_LIMIT = kinematic::EPISODE_STEP_LIMIT;
        using PARAMETERS_SPEC = l2f::ParametersBaseSpecification<T, TI, 4, EPISODE_STEP_LIMIT, REWARD_FUNCTION>;
        using PARAMETERS_TYPE = l2f::ParametersBase<PARAMETERS_SPEC>;
        static constexpr auto ACTION_INTERFACE = l2f::parameters::ActionInterface::DIRECT_MOTOR;
        static constexpr TI N_SUBSTEPS = 1;
        using STATE_TYPE = l2f::StateLastAction<l2f::StateSpecification<T, TI, l2f::StateBase<l2f::StateSpecification<T, TI>>>>;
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
        // the curriculum overwrites max_position and max_angle (the yaw offset of the kinematic body)
        static constexpr typename PARAMETERS_TYPE::MDP::Initialization init = {0, MAX_POSITION_OFFSET_FIRST, MAX_YAW_OFFSET_FIRST, 0, 0, true, -1, 1};
        // leaving the 1 m box around the target terminates: the kinematic body has no collisions, and the box keeps it in the clear space around the target
        static constexpr typename PARAMETERS_TYPE::MDP::Termination termination = {true, 1, 0, 10, 35, 10000, 50000};
        static constexpr typename PARAMETERS_TYPE::MDP mdp = {init, reward_function, {}, {}, termination};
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

    static constexpr TI N_TOTAL_SCENES = 16;
    static constexpr TI N_ACTIVE_SCENES = 4; // one World per active scene
    static constexpr TI N_ENVIRONMENTS_PER_SCENE = 64;
    static constexpr TI N_ENVIRONMENTS = N_ACTIVE_SCENES * N_ENVIRONMENTS_PER_SCENE;
    static constexpr TI ROLLOUT_STEPS = 64;
    static constexpr TI ROLLOUTS_PER_SCENE_SET = 8;
#ifdef RL_TOOLS_HYPERDRONE_KINEMATIC_STATE
    static constexpr TI N_ITERATIONS = 150;
#else
    static constexpr TI N_ITERATIONS = 500;
#endif
    static constexpr TI CHECKPOINT_INTERVAL = 100;
    static constexpr TI N_EXAMPLES = 8;
    // after training, the mean actions fly EVALUATION_ROLLOUTS rollouts from the last level's starts on every scene set
    static constexpr TI EVALUATION_ROLLOUTS = 8;
    // --output-videos: every VIDEO_INTERVAL iterations and at the end, a mosaic of all environments over enough consecutive rollouts to span an episode
    static constexpr TI VIDEO_INTERVAL = 100;
    static constexpr TI VIDEO_ROLLOUTS = (EPISODE_STEP_LIMIT + ROLLOUT_STEPS - 1) / ROLLOUT_STEPS;

    // many small updates per rollout (4 epochs of 32 minibatches) learn the image actor several times faster per sample than few large ones
    static constexpr TI BATCH_SIZE = 512;
    static constexpr TI CNN_CHANNELS = 8; // doubling over four stride-2 layers
    static constexpr TI IMAGE_EMBEDDING_DIM = 128;
    static constexpr TI ACTOR_HIDDEN_DIM = 64;
    static constexpr TI CRITIC_HIDDEN_DIM = 64;
    struct ADAM_PARAMETERS: nn::optimizers::adam::DEFAULT_PARAMETERS_TENSORFLOW<TYPE_POLICY>{
        static constexpr T ALPHA = 3e-4; // decays linearly to zero over the run: at a constant rate the image actor's precision plateaus
    };
    struct PPO_PARAMETERS: rl::algorithms::ppo::DefaultParameters<TYPE_POLICY, TI, BATCH_SIZE>{
        static constexpr TI N_EPOCHS = 4;
        static constexpr T GAMMA = 0.98;
        static constexpr T LAMBDA = 0.95;
        static constexpr T EPSILON_CLIP = 0.2;
        static constexpr T INITIAL_ACTION_STD = 0.5;
        static constexpr T ACTION_ENTROPY_COEFFICIENT = 0.001;
        static constexpr bool SHUFFLE_EPOCH = false; // the shuffle swaps rows on the host
    };
}
