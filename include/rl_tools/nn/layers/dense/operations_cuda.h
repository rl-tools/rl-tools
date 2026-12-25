#include "../../../version.h"
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_NN_LAYERS_DENSE_OPERATIONS_CUDA_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_NN_LAYERS_DENSE_OPERATIONS_CUDA_H

//#include "operations_generic.h"
#include "../../../devices/cuda.h"
#include "../../../nn/parameters/operations_cuda.h"
#include "../../../nn/nn.h"
#include "../../../mode/mode.h"

#include <cublas_v2.h>

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools{
    namespace nn::dense::cuda{
        template<typename T>
        RL_TOOLS_FUNCTION_PLACEMENT constexpr cudaDataType_t cublas_data_type();
        template<>
        RL_TOOLS_FUNCTION_PLACEMENT constexpr cudaDataType_t cublas_data_type<float>(){ return CUDA_R_32F; }
        template<>
        RL_TOOLS_FUNCTION_PLACEMENT constexpr cudaDataType_t cublas_data_type<double>(){ return CUDA_R_64F; }
        template<>
        RL_TOOLS_FUNCTION_PLACEMENT constexpr cudaDataType_t cublas_data_type<__nv_bfloat16>(){ return CUDA_R_16BF; }
    }
    namespace nn::dense::kernels{
        template<typename DEV_SPEC, typename SPEC, typename INITIALIZER_SPEC, typename RNG>
        __global__
        void init_weights_kernel(devices::CUDA<DEV_SPEC> device, nn::layers::dense::LayerForward<SPEC> layer, const nn::layers::dense::KaimingUniform<INITIALIZER_SPEC> initializer, RNG rng) {
            using DEVICE = devices::CUDA<DEV_SPEC>;
            using T = typename SPEC::TYPE_POLICY::DEFAULT;
            using TI = typename SPEC::TI;
            T gain;
            if constexpr(INITIALIZER_SPEC::INIT_LEGACY){
                T negative_slope = math::sqrt(device.math, (T)5);
                gain = math::sqrt(device.math, (T)2.0 / ((T)1.0 + negative_slope * negative_slope));
            }
            else{
                gain = math::sqrt(device.math, (T)2.0) * INITIALIZER_SPEC::SCALE;
            }
            T fan = SPEC::INPUT_DIM;
            T std = gain / math::sqrt(device.math, fan);
            T weight_bound = math::sqrt(device.math, (T)3.0) * std;
            T bias_bound = (T)1.0/math::sqrt(device.math, (T)SPEC::INPUT_DIM);
            TI output_pos = blockIdx.x * blockDim.x + threadIdx.x;
            static_assert(RNG::NUM_RNGS >= SPEC::OUTPUT_DIM);
            if(output_pos < SPEC::OUTPUT_DIM){
                auto& current_rng = get(rng.states, 0, output_pos);
                if constexpr(INITIALIZER_SPEC::INIT_LEGACY) {
                    set(device, layer.biases.parameters, (T)random::uniform_real_distribution(typename DEVICE::SPEC::RANDOM(), -bias_bound, bias_bound, current_rng), output_pos);
                }
                else{
                    set(device, layer.biases.parameters, 0, output_pos);
                }
                for(TI j = 0; j < SPEC::INPUT_DIM; j++) {
                    T value = random::uniform_real_distribution(typename DEVICE::SPEC::RANDOM(), -weight_bound, weight_bound, current_rng);
                    set(device, layer.weights.parameters, value, output_pos, j);
                }
            }
        }
    }
    
    template<typename DEV_SPEC, typename SPEC, typename INITIALIZER_SPEC, typename RNG, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void init_weights(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerForward<SPEC>& layer, const nn::layers::dense::KaimingUniform<INITIALIZER_SPEC>& initializer, RNG& rng){
        using DEVICE = devices::CUDA<DEV_SPEC>;
        constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_ACTIVATION_OUTPUT = 32;
        constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_ACTIVATION_OUTPUT = RL_TOOLS_DEVICES_CUDA_CEIL(SPEC::OUTPUT_DIM, BLOCKSIZE_ACTIVATION_OUTPUT);
        dim3 activation_grid(N_BLOCKS_ACTIVATION_OUTPUT);
        dim3 activation_block(BLOCKSIZE_ACTIVATION_OUTPUT);
        devices::cuda::TAG<DEVICE, true> tag_device{};
        nn::dense::kernels::init_weights_kernel<<<activation_grid, activation_block, 0, device.stream>>>(tag_device, layer, typename SPEC::CONFIG::INITIALIZER{}, rng);
        check_status(device);
    }
    template<typename DEV_SPEC, typename SPEC, typename RNG, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void init_weights(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerForward<SPEC>& layer, RNG& rng) {
        init_weights(device, layer, typename SPEC::INITIALIZER{}, rng);
    }
    namespace nn::dense::kernels{
        template<typename DEV_SPEC, typename SPEC, typename OUTPUT_SPEC>
        __global__ void
        set_biases_kernel(devices::CUDA<DEV_SPEC> device, const nn::layers::dense::LayerForward<SPEC> layer, Matrix<OUTPUT_SPEC> output) {
            using T = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Activation>;
            using TI = typename devices::CUDA<DEV_SPEC>::index_t;
            constexpr TI INPUT_DIM = SPEC::INPUT_DIM;
            constexpr TI OUTPUT_DIM = SPEC::OUTPUT_DIM;
            constexpr TI BATCH_SIZE = OUTPUT_SPEC::ROWS;

            TI output_pos = blockIdx.x * blockDim.x + threadIdx.x;
            TI batch_i = blockIdx.y * blockDim.y + threadIdx.y;
            if(output_pos < OUTPUT_DIM && batch_i < BATCH_SIZE){
                T bias = get(device, layer.biases.parameters, output_pos);
                set(output, batch_i, output_pos, bias);
            }
        }
        template<typename DEV_SPEC, typename SPEC, typename OUTPUT_SPEC, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
        void set_biases(devices::CUDA<DEV_SPEC>& device, const nn::layers::dense::LayerForward<SPEC>& layer, Matrix<OUTPUT_SPEC>& output) {
            using DEVICE = devices::CUDA<DEV_SPEC>;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_BIAS = 32;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_BIAS = RL_TOOLS_DEVICES_CUDA_CEIL(SPEC::OUTPUT_DIM, BLOCKSIZE_BIAS);
            constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_BATCH = 32;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_BATCH = RL_TOOLS_DEVICES_CUDA_CEIL(OUTPUT_SPEC::ROWS, BLOCKSIZE_BATCH);
            static_assert(N_BLOCKS_BATCH <= 65535, "CUDA launches at most 65535 blocks in y: the batch is too large for this block size");
            dim3 bias_grid(N_BLOCKS_BIAS, N_BLOCKS_BATCH);
            dim3 bias_block(BLOCKSIZE_BIAS, BLOCKSIZE_BATCH);
            devices::cuda::TAG<DEVICE, true> tag_device{};
            nn::dense::kernels::set_biases_kernel<<<bias_grid, bias_block, 0, device.stream>>>(tag_device, layer, output);
            check_status(device);
        }
        template<typename DEV_SPEC, typename SPEC, typename PRE_ACTIVATIONS_SPEC, typename OUTPUT_SPEC>
        __global__ void
        activation_kernel(devices::CUDA<DEV_SPEC> device, const nn::layers::dense::LayerForward<SPEC>& layer, Matrix<PRE_ACTIVATIONS_SPEC> pre_activations, Matrix<OUTPUT_SPEC> output) {
            using T = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Activation>;
            using TI = typename devices::CUDA<DEV_SPEC>::index_t;
            static_assert(PRE_ACTIVATIONS_SPEC::ROWS == OUTPUT_SPEC::ROWS);
            constexpr TI INPUT_DIM = SPEC::INPUT_DIM;
            constexpr TI OUTPUT_DIM = SPEC::OUTPUT_DIM;
            constexpr TI BATCH_SIZE = PRE_ACTIVATIONS_SPEC::ROWS;

            TI output_pos_x = blockIdx.x * blockDim.x + threadIdx.x;
            TI output_pos_y = blockIdx.y * blockDim.y + threadIdx.y;
            if(output_pos_x < OUTPUT_DIM && output_pos_y < BATCH_SIZE){
                set(output, output_pos_y, output_pos_x, rl_tools::activation<typename DEV_SPEC::MATH, T, SPEC::ACTIVATION_FUNCTION>(get(pre_activations, output_pos_y, output_pos_x)));
            }
        }
        template<typename DEV_SPEC, typename SPEC, typename PRE_ACTIVATIONS_SPEC, typename OUTPUT_SPEC, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
        void activation(devices::CUDA<DEV_SPEC>& device, const nn::layers::dense::LayerForward<SPEC>& layer, Matrix<PRE_ACTIVATIONS_SPEC>& pre_activations, Matrix<OUTPUT_SPEC>& output){
            using DEVICE = devices::CUDA<DEV_SPEC>;
            using TI = typename DEVICE::index_t;
            static_assert(PRE_ACTIVATIONS_SPEC::ROWS == OUTPUT_SPEC::ROWS);
            constexpr TI BATCH_SIZE = PRE_ACTIVATIONS_SPEC::ROWS;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_ACTIVATION_BATCH = 32;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_ACTIVATION_OUTPUT = 32;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_ACTIVATION_BATCH = RL_TOOLS_DEVICES_CUDA_CEIL(BATCH_SIZE, BLOCKSIZE_ACTIVATION_BATCH);
            constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_ACTIVATION_OUTPUT = RL_TOOLS_DEVICES_CUDA_CEIL(SPEC::OUTPUT_DIM, BLOCKSIZE_ACTIVATION_OUTPUT);
            static_assert(N_BLOCKS_ACTIVATION_BATCH <= 65535, "CUDA launches at most 65535 blocks in y: the batch is too large for this block size");
            dim3 activation_grid(N_BLOCKS_ACTIVATION_OUTPUT, N_BLOCKS_ACTIVATION_BATCH);
            dim3 activation_block(BLOCKSIZE_ACTIVATION_OUTPUT, BLOCKSIZE_ACTIVATION_BATCH);
            devices::cuda::TAG<DEVICE, true> tag_device{};
            nn::dense::kernels::activation_kernel<<<activation_grid, activation_block, 0, device.stream>>>(tag_device, layer, pre_activations, output);
            check_status(device);
        }
        template<typename DEV_SPEC, typename SPEC, typename PRE_ACTIVATIONS_SPEC, typename D_OUTPUT_SPEC, typename D_PRE_ACTIVATIONS_SPEC>
        __global__ void
        d_activation_kernel(devices::CUDA<DEV_SPEC> device, const nn::layers::dense::LayerForward<SPEC> layer, Matrix<PRE_ACTIVATIONS_SPEC> pre_activations, Matrix<D_OUTPUT_SPEC> d_output, Matrix<D_PRE_ACTIVATIONS_SPEC> d_pre_activations) {
            using T = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Gradient>;
            using TI = typename devices::CUDA<DEV_SPEC>::index_t;
            constexpr TI OUTPUT_DIM = SPEC::OUTPUT_DIM;
            static_assert(containers::check_structure<PRE_ACTIVATIONS_SPEC, D_OUTPUT_SPEC>);
            static_assert(containers::check_structure<D_OUTPUT_SPEC, D_PRE_ACTIVATIONS_SPEC>);
            constexpr TI BATCH_SIZE = PRE_ACTIVATIONS_SPEC::ROWS;

            TI output_i = blockIdx.x * blockDim.x + threadIdx.x;
            TI batch_i = blockIdx.y * blockDim.y + threadIdx.y;
            if(output_i < OUTPUT_DIM && batch_i < BATCH_SIZE){
                T d_pre_activation = d_activation_d_x<typename DEV_SPEC::MATH, T, SPEC::ACTIVATION_FUNCTION>(get(pre_activations, batch_i, output_i)) * get(d_output, batch_i, output_i);
                set(d_pre_activations, batch_i, output_i, d_pre_activation);
            }
        }
        template<typename DEV_SPEC, typename SPEC, typename PRE_ACTIVATIONS_SPEC, typename D_OUTPUT_SPEC, typename D_PRE_ACTIVATIONS_SPEC, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
        void d_activation(devices::CUDA<DEV_SPEC>& device, const nn::layers::dense::LayerForward<SPEC>& layer, Matrix<PRE_ACTIVATIONS_SPEC>& pre_activations, Matrix<D_OUTPUT_SPEC>& d_output, Matrix<D_PRE_ACTIVATIONS_SPEC>& d_pre_activations) {
            using DEVICE = devices::CUDA<DEV_SPEC>;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_ACTIVATION_OUTPUT = 32;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_ACTIVATION_OUTPUT = RL_TOOLS_DEVICES_CUDA_CEIL(SPEC::OUTPUT_DIM, BLOCKSIZE_ACTIVATION_OUTPUT);
            constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_ACTIVATION_BATCH = 32;
            constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_ACTIVATION_BATCH = RL_TOOLS_DEVICES_CUDA_CEIL(PRE_ACTIVATIONS_SPEC::ROWS, BLOCKSIZE_ACTIVATION_BATCH);
            static_assert(N_BLOCKS_ACTIVATION_BATCH <= 65535, "CUDA launches at most 65535 blocks in y: the batch is too large for this block size");
            dim3 activation_grid(N_BLOCKS_ACTIVATION_OUTPUT, N_BLOCKS_ACTIVATION_BATCH);
            dim3 activation_block(BLOCKSIZE_ACTIVATION_OUTPUT, BLOCKSIZE_ACTIVATION_BATCH);
            devices::cuda::TAG<DEVICE, true> tag_device{};
            nn::dense::kernels::d_activation_kernel<<<activation_grid, activation_block, 0, device.stream>>>(tag_device, layer, pre_activations, d_output, d_pre_activations);
            check_status(device);
        }
        template<typename DEV_SPEC, typename SPEC, typename PRE_ACTIVATIONS_SPEC, typename D_OUTPUT_SPEC, typename D_BIASES_SPEC, typename D_PRE_ACTIVATIONS_SPEC>
        __global__ void
        d_activation_accumulate_bias_gradient_kernel(devices::CUDA<DEV_SPEC> device, const nn::layers::dense::LayerForward<SPEC> layer, Matrix<PRE_ACTIVATIONS_SPEC> pre_activations, Matrix<D_OUTPUT_SPEC> d_output, Tensor<D_BIASES_SPEC> d_biases, Matrix<D_PRE_ACTIVATIONS_SPEC> d_pre_activations) {
            using T = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Gradient>;
            using ACCUMULATOR_TYPE = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Accumulator>;
            using TI = typename devices::CUDA<DEV_SPEC>::index_t;
            constexpr TI OUTPUT_DIM = SPEC::OUTPUT_DIM;
            static_assert(containers::check_structure<PRE_ACTIVATIONS_SPEC, D_OUTPUT_SPEC>);
            static_assert(containers::check_structure<D_OUTPUT_SPEC, D_PRE_ACTIVATIONS_SPEC>);
            constexpr TI BATCH_SIZE = PRE_ACTIVATIONS_SPEC::ROWS;
            static_assert(PRE_ACTIVATIONS_SPEC::COLS == D_BIASES_SPEC::SHAPE::FIRST);

            // One block per output channel; threads cooperatively traverse the batch dim.
            TI output_i = blockIdx.x;
            if(output_i >= OUTPUT_DIM) return;
            unsigned int tid = threadIdx.x;
            ACCUMULATOR_TYPE thread_acc = 0;
            for(TI batch_i = (TI)tid; batch_i < BATCH_SIZE; batch_i += (TI)blockDim.x){
                ACCUMULATOR_TYPE d_pre_activation_temp = d_activation_d_x<typename DEV_SPEC::MATH, ACCUMULATOR_TYPE, SPEC::ACTIVATION_FUNCTION>((ACCUMULATOR_TYPE)get(pre_activations, batch_i, output_i)) * (ACCUMULATOR_TYPE)get(d_output, batch_i, output_i);
                set(d_pre_activations, batch_i, output_i, (T)d_pre_activation_temp);
                thread_acc += d_pre_activation_temp;
            }
            for(unsigned int offset = 16; offset > 0; offset >>= 1){
                thread_acc += __shfl_down_sync(0xffffffffu, thread_acc, offset);
            }
            // Up to 256 threads = 8 warps per block.
            __shared__ ACCUMULATOR_TYPE warp_sums[8];
            unsigned int lane = tid & 31u;
            unsigned int warp_id = tid >> 5;
            if(lane == 0){
                warp_sums[warp_id] = thread_acc;
            }
            __syncthreads();
            if(warp_id == 0){
                unsigned int num_warps = (blockDim.x + 31u) >> 5;
                ACCUMULATOR_TYPE val = (lane < num_warps) ? warp_sums[lane] : (ACCUMULATOR_TYPE)0;
                for(unsigned int offset = 16; offset > 0; offset >>= 1){
                    val += __shfl_down_sync(0xffffffffu, val, offset);
                }
                if(lane == 0){
                    increment(device, d_biases, val, output_i);
                }
            }
        }
        template<typename DEV_SPEC, typename SPEC, typename PRE_ACTIVATIONS_SPEC, typename D_OUTPUT_SPEC, typename D_BIASES_SPEC, typename D_PRE_ACTIVATIONS_SPEC, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
        void d_activation_accumulate_bias_gradient(devices::CUDA<DEV_SPEC>& device, const nn::layers::dense::LayerForward<SPEC>& layer, Matrix<PRE_ACTIVATIONS_SPEC>& pre_activations, Matrix<D_OUTPUT_SPEC>& d_output, Tensor<D_BIASES_SPEC>& d_biases, Matrix<D_PRE_ACTIVATIONS_SPEC>& d_pre_activations) {
            using DEVICE = devices::CUDA<DEV_SPEC>;
            using TI = typename DEVICE::index_t;
            constexpr TI BATCH_SIZE = PRE_ACTIVATIONS_SPEC::ROWS;
            constexpr TI BLOCKSIZE = BATCH_SIZE >= 256 ? 256 : (BATCH_SIZE >= 128 ? 128 : (BATCH_SIZE >= 64 ? 64 : 32));
            dim3 activation_grid(SPEC::OUTPUT_DIM);
            dim3 activation_block(BLOCKSIZE);
            devices::cuda::TAG<DEVICE, true> tag_device{};
            nn::dense::kernels::d_activation_accumulate_bias_gradient_kernel<<<activation_grid, activation_block, 0, device.stream>>>(tag_device, layer, pre_activations, d_output, d_biases, d_pre_activations);
            check_status(device);
        }
        template<typename DEV_SPEC, typename SPEC, typename PARAMETERS>
        __global__
        void update_kernel(devices::CUDA<DEV_SPEC> device, nn::layers::dense::LayerGradient<SPEC> layer, nn::optimizers::Adam<PARAMETERS> optimizer) {
            // fully fused adam update
            using DEVICE = devices::CUDA<DEV_SPEC>;
            using TO = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::OptimizerState>;
            using T_PARAMETER = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Parameter>;
            using T_MASTER_PARAMETER = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::MasterParameter>;
            static constexpr bool USE_MASTER_PARAMETERS = SPEC::TYPE_POLICY::template IS_SET<numeric_types::categories::MasterParameter> && !utils::typing::is_same_v<T_PARAMETER, T_MASTER_PARAMETER>;
            using TI = typename DEVICE::index_t;
            constexpr TI INPUT_DIM = SPEC::INPUT_DIM;
            constexpr TI OUTPUT_DIM = SPEC::OUTPUT_DIM;

            const auto& optimizer_parameters = get_ref(device, optimizer.parameters, 0);

            TI input_i = blockIdx.x * blockDim.x + threadIdx.x;
            TI output_i = blockIdx.y * blockDim.y + threadIdx.y;
            if(input_i < INPUT_DIM && output_i < OUTPUT_DIM){
                if(input_i == 0){
                    // bias
                    TO bias_value;
                    if constexpr(USE_MASTER_PARAMETERS){
                        bias_value = (TO)get(device, layer.biases.master_parameters, output_i);
                    }
                    else{
                        bias_value = (TO)get(device, layer.biases.parameters, output_i);
                    }
                    TO d_bias = (TO)get(device, layer.biases.gradient, output_i);
                    TO d_bias_first_order_moment = optimizer_parameters.beta_1 * (TO)get(device, layer.biases.gradient_first_order_moment, output_i) + (1 - optimizer_parameters.beta_1) * d_bias;
                    set(device, layer.biases.gradient_first_order_moment, d_bias_first_order_moment, output_i);
                    TO d_bias_second_order_moment = optimizer_parameters.beta_2 * (TO)get(device, layer.biases.gradient_second_order_moment, output_i) + (1 - optimizer_parameters.beta_2) * d_bias * d_bias;
                    set(device, layer.biases.gradient_second_order_moment, d_bias_second_order_moment, output_i);
                    TO pre_sqrt_term = d_bias_second_order_moment * (TO)get(device, optimizer.second_order_moment_bias_correction, 0);
                    pre_sqrt_term = math::max(device.math, pre_sqrt_term, (TO)optimizer_parameters.epsilon_sqrt);
                    TO bias_update = optimizer_parameters.alpha * (TO)get(device, optimizer.first_order_moment_bias_correction, 0) * d_bias_first_order_moment / (math::sqrt(typename DEVICE::SPEC::MATH_DEVICE_ACCURATE(), pre_sqrt_term) + optimizer_parameters.epsilon);
                    bias_value -= bias_update;
                    if constexpr(USE_MASTER_PARAMETERS){
                        set(device, layer.biases.master_parameters, (T_MASTER_PARAMETER)bias_value, output_i);
                    }
                    set(device, layer.biases.parameters, (T_PARAMETER)bias_value, output_i);
                }
                {
                    // weight
                    TO weight_value;
                    if constexpr(USE_MASTER_PARAMETERS){
                        weight_value = (TO)get(device, layer.weights.master_parameters, output_i, input_i);
                    }
                    else{
                        weight_value = (TO)get(device, layer.weights.parameters, output_i, input_i);
                    }
                    TO d_weight = (TO)get(device, layer.weights.gradient, output_i, input_i);
                    TO d_weight_first_order_moment = optimizer_parameters.beta_1 * (TO)get(device, layer.weights.gradient_first_order_moment, output_i, input_i) + (1 - optimizer_parameters.beta_1) * d_weight;
                    set(device, layer.weights.gradient_first_order_moment, d_weight_first_order_moment, output_i, input_i);
                    TO d_weight_second_order_moment = optimizer_parameters.beta_2 * (TO)get(device, layer.weights.gradient_second_order_moment, output_i, input_i) + (1 - optimizer_parameters.beta_2) * d_weight * d_weight;
                    set(device, layer.weights.gradient_second_order_moment, d_weight_second_order_moment, output_i, input_i);
                    TO pre_sqrt_term = d_weight_second_order_moment * (TO)get(device, optimizer.second_order_moment_bias_correction, 0);
                    pre_sqrt_term = math::max(device.math, pre_sqrt_term, (TO)optimizer_parameters.epsilon_sqrt);
                    TO weight_update = optimizer_parameters.alpha * (TO)get(device, optimizer.first_order_moment_bias_correction, 0) * d_weight_first_order_moment / (math::sqrt(typename DEVICE::SPEC::MATH_DEVICE_ACCURATE(), pre_sqrt_term) + optimizer_parameters.epsilon);
                    weight_value -= weight_update;
                    if constexpr(USE_MASTER_PARAMETERS){
                        set(device, layer.weights.master_parameters, (T_MASTER_PARAMETER)weight_value, output_i, input_i);
                    }
                    set(device, layer.weights.parameters, (T_PARAMETER)weight_value, output_i, input_i);
                }
            }
        }
    }

    template<typename DEV_SPEC, typename LAYER_SPEC, typename INPUT_SPEC, typename OUTPUT_SPEC, typename RNG, typename MODE = mode::Default<>, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    RL_TOOLS_FUNCTION_PLACEMENT void evaluate(devices::CUDA<DEV_SPEC>& device, const nn::layers::dense::LayerForward<LAYER_SPEC>& layer, const Matrix<INPUT_SPEC>& input, Matrix<OUTPUT_SPEC>& output, nn::layers::dense::Buffer&, RNG& rng, const Mode<MODE>& mode = Mode<mode::Default<>>{}){
        // Warning do not use the same buffer for input and output!
        static_assert(nn::layers::dense::check_input_output<LAYER_SPEC, INPUT_SPEC, OUTPUT_SPEC>);
        static_assert(INPUT_SPEC::COL_PITCH == 1);
        static_assert(OUTPUT_SPEC::COL_PITCH == 1);
        static_assert(decltype(layer.weights.parameters)::SPEC::STRIDE::template GET<1> == 1);
        using WEIGHT_TYPE = typename decltype(layer.weights.parameters)::T;
        using INPUT_TYPE = typename INPUT_SPEC::T;
        using OUTPUT_TYPE = typename OUTPUT_SPEC::T;
        constexpr auto BATCH_SIZE = INPUT_SPEC::ROWS;
        using DEVICE = devices::CUDA<DEV_SPEC>;
        using T = WEIGHT_TYPE;
        using TI = typename DEVICE::index_t;
        {
            nn::dense::kernels::set_biases(device, layer, output);

            // op(A) m x k = WEIGHTS^T^T (O x I)
            // op(B) k x n = INPUT^T     (I x B)
            // op(C) m x n = OUTPUT^T    (O x B)
            constexpr auto m = LAYER_SPEC::OUTPUT_DIM;
            constexpr auto k = LAYER_SPEC::INPUT_DIM;
            constexpr auto n = BATCH_SIZE;
            cublasStatus_t stat;
            if constexpr(utils::typing::is_same_v<T, float>){
                constexpr T alpha = 1, beta = 1;
                stat = cublasSgemm(device.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, (T*)layer.weights.parameters._data, decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, (T*)input._data, row_pitch(input), &beta, (T*)output._data, row_pitch(output));
            }
            else if constexpr(utils::typing::is_same_v<T, double>){
                constexpr T alpha = 1, beta = 1;
                stat = cublasDgemm(device.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, (T*)layer.weights.parameters._data, decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, (T*)input._data, row_pitch(input), &beta, (T*)output._data, row_pitch(output));
            }
            else{
                const float alpha = 1, beta = 1;
                stat = cublasGemmEx(device.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, layer.weights.parameters._data, nn::dense::cuda::cublas_data_type<WEIGHT_TYPE>(), decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, input._data, nn::dense::cuda::cublas_data_type<INPUT_TYPE>(), row_pitch(input), &beta, output._data, nn::dense::cuda::cublas_data_type<OUTPUT_TYPE>(), row_pitch(output), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            check_cublas_call(device, stat, "cublas?gemm evaluate");
            nn::dense::kernels::activation(device, layer, output, output);
        }
    }

    template<typename DEV_SPEC, typename LAYER_SPEC, typename INPUT_SPEC, typename OUTPUT_SPEC, typename RNG, typename MODE = mode::Default<>, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    RL_TOOLS_FUNCTION_PLACEMENT void forward(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerBackward<LAYER_SPEC>& layer, const Matrix<INPUT_SPEC>& input, Matrix<OUTPUT_SPEC>& output, nn::layers::dense::Buffer& buffer, RNG& rng, const Mode<MODE>& mode = Mode<mode::Default<>>{}) {
        // Warning do not use the same buffer for input and output!
        static_assert(nn::layers::dense::check_input_output<LAYER_SPEC, INPUT_SPEC, OUTPUT_SPEC>);
        static_assert(INPUT_SPEC::COL_PITCH == 1);
        static_assert(OUTPUT_SPEC::COL_PITCH == 1);
        static_assert(decltype(layer.weights.parameters)::SPEC::STRIDE::template GET<1> == 1);
        using WEIGHT_TYPE = typename decltype(layer.weights.parameters)::T;
        using INPUT_TYPE = typename INPUT_SPEC::T;
        using OUTPUT_TYPE = typename OUTPUT_SPEC::T;
        constexpr auto BATCH_SIZE = INPUT_SPEC::ROWS;
        using T = WEIGHT_TYPE;
        using TI = typename devices::CUDA<DEV_SPEC>::index_t;

        // op(A) m x k = weights^T^T (O x I)
        // op(B) k x n = input^T     (I x B)
        // op(C) m x n = output^T    (O x B)
        constexpr auto m = LAYER_SPEC::OUTPUT_DIM;
        constexpr auto k = LAYER_SPEC::INPUT_DIM;
        constexpr auto n = BATCH_SIZE;

        nn::dense::kernels::set_biases(device, layer, output);

        cublasStatus_t stat;
        if constexpr(utils::typing::is_same_v<T, float>){
            constexpr T alpha = 1, beta = 1;
            stat = cublasSgemm(device.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, (T*)layer.weights.parameters._data, decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, (T*)input._data, row_pitch(input), &beta, (T*)output._data, row_pitch(output));
        }
        else if constexpr(utils::typing::is_same_v<T, double>){
            constexpr T alpha = 1, beta = 1;
            stat = cublasDgemm(device.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, (T*)layer.weights.parameters._data, decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, (T*)input._data, row_pitch(input), &beta, (T*)output._data, row_pitch(output));
        }
        else{
            const float alpha = 1, beta = 1;
            stat = cublasGemmEx(device.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, layer.weights.parameters._data, nn::dense::cuda::cublas_data_type<WEIGHT_TYPE>(), decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, input._data, nn::dense::cuda::cublas_data_type<INPUT_TYPE>(), row_pitch(input), &beta, output._data, nn::dense::cuda::cublas_data_type<OUTPUT_TYPE>(), row_pitch(output), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        check_cublas_call(device, stat, "cublas?gemm forward");

        copy(device, device, output, layer.pre_activations);

        nn::dense::kernels::activation(device, layer, output, output);
    }

    template<typename DEV_SPEC, typename LAYER_SPEC, typename D_OUTPUT_SPEC, typename D_INPUT_SPEC, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void backward_input_additional(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerGradient<LAYER_SPEC>& layer, Matrix<D_OUTPUT_SPEC>& d_output, Matrix<D_INPUT_SPEC>& d_input) {
        static_assert(nn::layers::dense::check_input_output<LAYER_SPEC, D_INPUT_SPEC, D_OUTPUT_SPEC>);
        static_assert(D_OUTPUT_SPEC::COL_PITCH == 1);
        static_assert(D_INPUT_SPEC::COL_PITCH == 1);
        static_assert(decltype(layer.weights.gradient)::SPEC::STRIDE::template GET<1> == 1);
        using WEIGHT_TYPE = typename decltype(layer.weights.parameters)::T;
        using D_OUTPUT_TYPE = typename D_OUTPUT_SPEC::T;
        using D_INPUT_TYPE = typename D_INPUT_SPEC::T;

        constexpr auto INPUT_DIM = LAYER_SPEC::INPUT_DIM;
        constexpr auto OUTPUT_DIM = LAYER_SPEC::OUTPUT_DIM;
        constexpr auto BATCH_SIZE = D_INPUT_SPEC::ROWS;
        using T = WEIGHT_TYPE;
        using TI = typename devices::CUDA<DEV_SPEC>::index_t;
        {
            // d_input
            // op(A) m x k = weights^T  (I x O)
            // op(B) k x n = d_output^T (O x B)
            // op(C) m x n = d_input^T  (I x B)

            constexpr auto m = LAYER_SPEC::INPUT_DIM;
            constexpr auto n = BATCH_SIZE;
            constexpr auto k = LAYER_SPEC::OUTPUT_DIM;

            cublasStatus_t stat;
            if constexpr(utils::typing::is_same_v<T, float>){
                constexpr T alpha = 1, beta = 0;
                stat = cublasSgemm(device.handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, (T*)layer.weights.parameters._data, decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, (T*)d_output._data, row_pitch(d_output), &beta, (T*)d_input._data, row_pitch(d_input));
            }
            else if constexpr(utils::typing::is_same_v<T, double>){
                constexpr T alpha = 1, beta = 0;
                stat = cublasDgemm(device.handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, (T*)layer.weights.parameters._data, decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, (T*)d_output._data, row_pitch(d_output), &beta, (T*)d_input._data, row_pitch(d_input));
            }
            else{
                const float alpha = 1, beta = 0;
                stat = cublasGemmEx(device.handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, layer.weights.parameters._data, nn::dense::cuda::cublas_data_type<WEIGHT_TYPE>(), decltype(layer.weights.parameters)::SPEC::STRIDE::FIRST, d_output._data, nn::dense::cuda::cublas_data_type<D_OUTPUT_TYPE>(), row_pitch(d_output), &beta, d_input._data, nn::dense::cuda::cublas_data_type<D_INPUT_TYPE>(), row_pitch(d_input), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            check_cublas_call(device, stat, "cublas?gemm backward_input");
        }
    }
    template<typename DEV_SPEC, typename LAYER_SPEC, typename INPUT_SPEC, typename D_OUTPUT_SPEC, typename MODE = mode::Default<>, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void backward(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerGradient<LAYER_SPEC>& layer, const Matrix<INPUT_SPEC>& input, Matrix<D_OUTPUT_SPEC>& d_output, nn::layers::dense::Buffer&, const Mode<MODE>& mode = Mode<mode::Default<>>{}) {
        // Warning do not reuse d_output as d_output is used as a temporary buffer
        // todo: create sparate function that does not set d_input (to save cost on backward pass for the first layer)
        // todo: think about storing gradient in column major order to avoid iterating over the minor dimension
        static_assert(nn::layers::dense::check_input_output<LAYER_SPEC, INPUT_SPEC, D_OUTPUT_SPEC>);
        static_assert(INPUT_SPEC::COL_PITCH == 1);
        static_assert(D_OUTPUT_SPEC::COL_PITCH == 1);
        static_assert(decltype(layer.weights.gradient)::SPEC::STRIDE::template GET<1> == 1);
        using WEIGHT_TYPE = typename decltype(layer.weights.parameters)::T;
        using INPUT_TYPE = typename INPUT_SPEC::T;
        using D_OUTPUT_TYPE = typename D_OUTPUT_SPEC::T;
        using GRADIENT_TYPE = typename decltype(layer.weights.gradient)::T;

        constexpr auto INPUT_DIM = LAYER_SPEC::INPUT_DIM;
        constexpr auto OUTPUT_DIM = LAYER_SPEC::OUTPUT_DIM;
        constexpr auto BATCH_SIZE = D_OUTPUT_SPEC::ROWS;
        using T = WEIGHT_TYPE;
        using TI = typename devices::CUDA<DEV_SPEC>::index_t;

        {
            // weights.gradient
            // op(A) m x k = input^T       (I x B)
            // op(B) k x n = d_output^T^T  (B x O)
            // op(C) m x n = d_weights^T   (I x O)

            constexpr auto m = LAYER_SPEC::INPUT_DIM;
            constexpr auto n = LAYER_SPEC::OUTPUT_DIM;
            constexpr auto k = BATCH_SIZE;

            nn::dense::kernels::d_activation_accumulate_bias_gradient(device, layer, layer.pre_activations, d_output, layer.biases.gradient, d_output);

            cublasStatus_t stat;
            if constexpr(utils::typing::is_same_v<T, float>){
                constexpr T alpha = 1, beta = 1;
                stat = cublasSgemm(device.handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, (T*)input._data, row_pitch(input), (T*)d_output._data, row_pitch(d_output), &beta, (T*)layer.weights.gradient._data, decltype(layer.weights.gradient)::SPEC::STRIDE::FIRST);
            }
            else if constexpr(utils::typing::is_same_v<T, double>){
                constexpr T alpha = 1, beta = 1;
                stat = cublasDgemm(device.handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, (T*)input._data, row_pitch(input), (T*)d_output._data, row_pitch(d_output), &beta, (T*)layer.weights.gradient._data, decltype(layer.weights.gradient)::SPEC::STRIDE::FIRST);
            }
            else{
                const float alpha = 1, beta = 1;
                stat = cublasGemmEx(device.handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, input._data, nn::dense::cuda::cublas_data_type<INPUT_TYPE>(), row_pitch(input), d_output._data, nn::dense::cuda::cublas_data_type<D_OUTPUT_TYPE>(), row_pitch(d_output), &beta, layer.weights.gradient._data, nn::dense::cuda::cublas_data_type<GRADIENT_TYPE>(), decltype(layer.weights.gradient)::SPEC::STRIDE::FIRST, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            check_cublas_call(device, stat, "cublas?gemm backward_weight");
        }
    }
    template<typename DEV_SPEC, typename LAYER_SPEC, typename INPUT_SPEC, typename D_OUTPUT_SPEC, typename D_INPUT_SPEC, typename MODE = mode::Default<>, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    RL_TOOLS_FUNCTION_PLACEMENT void backward_full(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerGradient<LAYER_SPEC>& layer, const Matrix<INPUT_SPEC>& input, Matrix<D_OUTPUT_SPEC>& d_output, Matrix<D_INPUT_SPEC>& d_input, nn::layers::dense::Buffer& buffer, const Mode<MODE>& mode = Mode<mode::Default<>>{}) {
        backward(device, layer, input, d_output, buffer, mode);
        backward_input_additional(device, layer, d_output, d_input);
    }
    template<typename DEV_SPEC, typename LAYER_SPEC, typename D_OUTPUT_SPEC, typename D_INPUT_SPEC, typename MODE = mode::Default<>, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void backward_input(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerGradient<LAYER_SPEC>& layer, Matrix<D_OUTPUT_SPEC>& d_output, Matrix<D_INPUT_SPEC>& d_input, nn::layers::dense::Buffer& buffer, const Mode<MODE>& mode = Mode<mode::Default<>>{}) {
        nn::dense::kernels::d_activation(device, layer, layer.pre_activations, d_output, d_output);
        backward_input_additional(device, layer, d_output, d_input);
    }

    template<typename DEV_SPEC, typename SPEC, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void zero_gradient(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerGradient<SPEC>& layer) {
        check_cuda_call(device, cudaMemsetAsync(layer.weights.gradient._data, 0, decltype(layer.weights.gradient)::SPEC::SIZE_BYTES, device.stream), "cudaMemsetAsync dense weights.gradient");
        check_status(device);
        check_cuda_call(device, cudaMemsetAsync(layer.biases.gradient._data, 0, decltype(layer.biases.gradient)::SPEC::SIZE_BYTES, device.stream), "cudaMemsetAsync dense biases.gradient");
        check_status(device);
    }
    template<typename DEV_SPEC, typename SPEC, typename PARAMETERS, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void _reset_optimizer_state(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerGradient<SPEC>& layer, nn::optimizers::Adam<PARAMETERS>& optimizer) {
        check_cuda_call(device, cudaMemsetAsync(layer.weights.gradient_first_order_moment._data, 0, decltype(layer.weights.gradient_first_order_moment)::SPEC::SIZE_BYTES, device.stream), "cudaMemsetAsync dense weights.m1");
        check_status(device);
        check_cuda_call(device, cudaMemsetAsync(layer.weights.gradient_second_order_moment._data, 0, decltype(layer.weights.gradient_second_order_moment)::SPEC::SIZE_BYTES, device.stream), "cudaMemsetAsync dense weights.m2");
        check_status(device);
        check_cuda_call(device, cudaMemsetAsync(layer.biases.gradient_first_order_moment._data, 0, decltype(layer.biases.gradient_first_order_moment)::SPEC::SIZE_BYTES, device.stream), "cudaMemsetAsync dense biases.m1");
        check_status(device);
        check_cuda_call(device, cudaMemsetAsync(layer.biases.gradient_second_order_moment._data, 0, decltype(layer.biases.gradient_second_order_moment)::SPEC::SIZE_BYTES, device.stream), "cudaMemsetAsync dense biases.m2");
        check_status(device);
        using T_PARAMETER = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::Parameter>;
        using T_MASTER_PARAMETER = typename SPEC::TYPE_POLICY::template GET<numeric_types::categories::MasterParameter>;
        constexpr bool USE_MASTER_PARAMETERS = SPEC::TYPE_POLICY::template IS_SET<numeric_types::categories::MasterParameter> && !utils::typing::is_same_v<T_PARAMETER, T_MASTER_PARAMETER>;
        if constexpr(USE_MASTER_PARAMETERS){
            copy(device, device, layer.weights.parameters, layer.weights.master_parameters);
            copy(device, device, layer.biases.parameters, layer.biases.master_parameters);
        }
    }

    template<typename DEV_SPEC, typename SPEC, typename PARAMETERS, typename rl_tools::utils::typing::enable_if<!DEV_SPEC::TAG, int>::type = 0>
    void update(devices::CUDA<DEV_SPEC>& device, nn::layers::dense::LayerGradient<SPEC>& layer, nn::optimizers::Adam<PARAMETERS>& optimizer) {
        using DEVICE = devices::CUDA<DEV_SPEC>;
        constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_ACTIVATION_OUTPUT = 32;
        constexpr typename devices::CUDA<DEV_SPEC>::index_t BLOCKSIZE_ACTIVATION_INPUT = 32;
        constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_ACTIVATION_OUTPUT = RL_TOOLS_DEVICES_CUDA_CEIL(SPEC::OUTPUT_DIM, BLOCKSIZE_ACTIVATION_OUTPUT);
        constexpr typename devices::CUDA<DEV_SPEC>::index_t N_BLOCKS_ACTIVATION_INPUT = RL_TOOLS_DEVICES_CUDA_CEIL(SPEC::INPUT_DIM, BLOCKSIZE_ACTIVATION_INPUT);
        dim3 activation_grid(N_BLOCKS_ACTIVATION_INPUT, N_BLOCKS_ACTIVATION_OUTPUT);
        dim3 activation_block(BLOCKSIZE_ACTIVATION_INPUT, BLOCKSIZE_ACTIVATION_OUTPUT);
        devices::cuda::TAG<DEVICE, true> tag_device{};
        nn::dense::kernels::update_kernel<<<activation_grid, activation_block, 0, device.stream>>>(tag_device, layer, optimizer);
        check_status(device);
    }
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
