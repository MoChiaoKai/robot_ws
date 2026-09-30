#pragma once
#include <vector>

namespace dynoplan {

void launch_gpu_beam_search_flattened(
    int num_primitives,
    int max_length,
    const float* prim_states,
    const float* prim_costs,
    const float* prim_starts,
    const float* prim_ends,
    const int* prim_lens,
    const float* start_state,
    const float* goal_state,
    int num_obstacles,
    const float* obstacles,
    float delta = 0.8f,
    float alpha = 0.5f,
    float cost_delta_factor = 1.0f,
    std::vector<int>* out_path_prims = nullptr
);

} // namespace dynoplan
