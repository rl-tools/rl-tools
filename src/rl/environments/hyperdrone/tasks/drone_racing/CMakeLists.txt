set(TARGET_NAME rl_environments_hyperdrone_tasks_drone_racing_ppo_cuda)
add_executable(${TARGET_NAME} training.cu)
target_link_libraries(${TARGET_NAME} PRIVATE RLtools::RLtools hyperlux_backend hyperlux_stb)
set_target_properties(${TARGET_NAME} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
