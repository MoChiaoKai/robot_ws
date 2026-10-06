#include <stdio.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include "dynoplan/dbastar/gpu_search.cuh"

namespace dynoplan {

#define MAX_BEAM_SIZE 1000
#define MAX_NODES 1000000

struct Node {
    float x, y, theta, v, w;
    float cost;
    int parent_idx;
    int prim_idx;
};

__device__ bool check_collision(float x, float y, int num_obstacles, const float* obstacles) {
    for (int i = 0; i < num_obstacles; i++) {
        float cx = obstacles[i*4 + 0];
        float cy = obstacles[i*4 + 1];
        float sx = obstacles[i*4 + 2];
        float sy = obstacles[i*4 + 3];
        float dx = abs(x - cx) - sx/2.0f;
        float dy = abs(y - cy) - sy/2.0f;
        dx = dx > 0 ? dx : 0;
        dy = dy > 0 ? dy : 0;
        if (dx*dx + dy*dy < 0.25f*0.25f) { // 0.25m safety radius
            return true;
        }
    }
    return false;
}

__global__ void expand_kernel(
    int num_beam, int num_primitives, int max_length,
    const Node* current_beam,
    const float* prim_states, const float* prim_costs,
    const float* prim_starts, const float* prim_ends, const int* prim_lens,
    int num_obstacles, const float* obstacles,
    Node* successors, int global_parent_offset,
    int step,
    float delta_tol, float cost_delta_factor, float weight_v, float weight_w,
    int* d_stats
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_beam * num_primitives) return;

    int beam_idx = tid / num_primitives;
    int prim_idx = tid % num_primitives;

    Node parent = current_beam[beam_idx];
    if (parent.cost >= 1e8f) {
        successors[tid].cost = 1e9f;
        return;
    }
    
    float pv = prim_starts[prim_idx * 2 + 0];
    float pw = prim_starts[prim_idx * 2 + 1];
    
    // DB-A* Discontinuity check: delta gap in (v, w) velocity space
    // Metric aligned with Jackal's distance weights: weight_v = 0.2, weight_w = 0.2
    float dv = parent.v - pv;
    float dw = parent.w - pw;
    float gap_dist = sqrtf((weight_v * dv) * (weight_v * dv) + (weight_w * dw) * (weight_w * dw));
    
    if (gap_dist > delta_tol) {
        successors[tid].cost = 1e9f;
        return;
    }

    if (d_stats) {
        atomicAdd(&d_stats[0], 1); // passed gap check
    }

    int len = prim_lens[prim_idx];
    float cos_th = cos(parent.theta);
    float sin_th = sin(parent.theta);

    bool collision = false;
    for (int t = 0; t < len; t++) {
        int offset = prim_idx * max_length * 5 + t * 5;
        float px = prim_states[offset + 0];
        float py = prim_states[offset + 1];
        
        float wx = parent.x + px * cos_th - py * sin_th;
        float wy = parent.y + px * sin_th + py * cos_th;
        
        if (check_collision(wx, wy, num_obstacles, obstacles)) {
            collision = true;
            break;
        }
    }

    if (collision) {
        successors[tid].cost = 1e9f;
    } else {
        if (d_stats) {
            atomicAdd(&d_stats[1], 1); // passed collision check
        }
        float ex = prim_ends[prim_idx * 5 + 0];
        float ey = prim_ends[prim_idx * 5 + 1];
        float eth = prim_ends[prim_idx * 5 + 2];
        float ev = prim_ends[prim_idx * 5 + 3];
        float ew = prim_ends[prim_idx * 5 + 4];

        Node child;
        child.x = parent.x + ex * cos_th - ey * sin_th;
        child.y = parent.y + ex * sin_th + ey * cos_th;
        child.theta = parent.theta + eth;
        
        while (child.theta > M_PI) child.theta -= 2 * M_PI;
        while (child.theta < -M_PI) child.theta += 2 * M_PI;
        
        child.v = ev;
        child.w = ew;
        // DB-A* gScore: motion cost + discontinuity penalty cost
        float gap_penalty = cost_delta_factor * gap_dist;
        child.cost = parent.cost + prim_costs[prim_idx] + gap_penalty;
        child.parent_idx = global_parent_offset + beam_idx;
        child.prim_idx = prim_idx;

        successors[tid] = child;
    }
}


__global__ void init_keys_kernel(int N, const Node* successors, float* keys, int* vals, float goal_x, float goal_y) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        float cost = successors[tid].cost;
        if (cost < 1e8f) {
            float dx = successors[tid].x - goal_x;
            float dy = successors[tid].y - goal_y;
            cost += sqrt(dx*dx + dy*dy) * 1.5f; // A* heuristic weight
        }
        keys[tid] = cost;
        vals[tid] = tid;
    }
}

__global__ void extract_top_kernel(int N, const Node* successors, const int* vals, Node* current_beam, Node* global_nodes, int global_offset) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        int best_idx = vals[tid];
        Node n = successors[best_idx];
        current_beam[tid] = n;
        global_nodes[global_offset + tid] = n;
    }
}

void launch_gpu_beam_search_flattened(
    int num_primitives, int max_length,
    const float* prim_states, const float* prim_costs,
    const float* prim_starts, const float* prim_ends, const int* prim_lens,
    const float* start_state, const float* goal_state,
    int num_obstacles, const float* obstacles,
    float delta, float alpha, float cost_delta_factor,
    std::vector<int>* out_path_prims
) {
    auto t_total_start = std::chrono::high_resolution_clock::now();
    float delta_tol = alpha * delta;
    float weight_v = 0.2f;
    float weight_w = 0.2f;

    printf("========================================\n");
    printf("[CUDA] Initializing GPU Beam Search with DB-A* Delta Gap...\n");
    printf("[CUDA] Parameters: delta=%.3f, alpha=%.3f -> delta_tol=%.3f (w_v=%.2f, w_w=%.2f, cost_factor=%.2f)\n",
           delta, alpha, delta_tol, weight_v, weight_w, cost_delta_factor);
    
    // Allocate device memory for static data
    float *d_prim_states, *d_prim_costs, *d_prim_starts, *d_prim_ends, *d_obstacles;
    int *d_prim_lens;
    cudaMalloc(&d_prim_states, num_primitives * max_length * 5 * sizeof(float));
    cudaMalloc(&d_prim_costs, num_primitives * sizeof(float));
    cudaMalloc(&d_prim_starts, num_primitives * 2 * sizeof(float));
    cudaMalloc(&d_prim_ends, num_primitives * 5 * sizeof(float));
    cudaMalloc(&d_prim_lens, num_primitives * sizeof(int));
    cudaMalloc(&d_obstacles, num_obstacles * 4 * sizeof(float));

    cudaMemcpy(d_prim_states, prim_states, num_primitives * max_length * 5 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_prim_costs, prim_costs, num_primitives * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_prim_starts, prim_starts, num_primitives * 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_prim_ends, prim_ends, num_primitives * 5 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_prim_lens, prim_lens, num_primitives * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_obstacles, obstacles, num_obstacles * 4 * sizeof(float), cudaMemcpyHostToDevice);

    // Allocate dynamic search memory
    Node* d_current_beam;
    Node* d_successors;
    Node* d_global_nodes;
    float *d_keys_in, *d_keys_out;
    int *d_vals_in, *d_vals_out;
    
    int max_successors = MAX_BEAM_SIZE * num_primitives;
    cudaMalloc(&d_current_beam, MAX_BEAM_SIZE * sizeof(Node));
    cudaMalloc(&d_successors, max_successors * sizeof(Node));
    cudaMalloc(&d_global_nodes, MAX_NODES * sizeof(Node));
    cudaMalloc(&d_keys_in, max_successors * sizeof(float));
    cudaMalloc(&d_keys_out, max_successors * sizeof(float));
    cudaMalloc(&d_vals_in, max_successors * sizeof(int));
    cudaMalloc(&d_vals_out, max_successors * sizeof(int));
    
    int* d_stats;
    cudaMalloc(&d_stats, 2 * sizeof(int));

    void* d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out, max_successors);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    // Initialize start node
    Node start_node;
    start_node.x = start_state[0];
    start_node.y = start_state[1];
    start_node.theta = start_state[2];
    start_node.v = start_state[3];
    start_node.w = start_state[4];
    start_node.cost = 0;
    start_node.parent_idx = -1;
    start_node.prim_idx = -1;

    cudaMemcpy(&d_current_beam[0], &start_node, sizeof(Node), cudaMemcpyHostToDevice);
    cudaMemcpy(&d_global_nodes[0], &start_node, sizeof(Node), cudaMemcpyHostToDevice);

    int current_beam_size = 1;
    int global_node_count = 1;
    
    float goal_x = goal_state[0];
    float goal_y = goal_state[1];

    printf("[CUDA] Starting iterations...\n");
    
    bool found = false;
    Node best_node;
    int finished_step = 0;
    float final_dist = 999.0f;

    auto t_search_start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < 50; step++) {
        finished_step = step + 1;
        int threadsPerBlock = 256;
        int num_expansions = current_beam_size * num_primitives;
        int blocks = (num_expansions + threadsPerBlock - 1) / threadsPerBlock;

        cudaMemset(d_stats, 0, 2 * sizeof(int));

        expand_kernel<<<blocks, threadsPerBlock>>>(
            current_beam_size, num_primitives, max_length,
            d_current_beam,
            d_prim_states, d_prim_costs, d_prim_starts, d_prim_ends, d_prim_lens,
            num_obstacles, d_obstacles,
            d_successors, global_node_count - current_beam_size,
            step,
            delta_tol, cost_delta_factor, weight_v, weight_w,
            d_stats
        );
        cudaDeviceSynchronize();

        int h_stats[2];
        cudaMemcpy(h_stats, d_stats, 2 * sizeof(int), cudaMemcpyDeviceToHost);

        // Initialize keys and values for CUB RadixSort
        init_keys_kernel<<<blocks, threadsPerBlock>>>(num_expansions, d_successors, d_keys_in, d_vals_in, goal_x, goal_y);
        cudaDeviceSynchronize();

        // 100% GPU End-to-End Sorting using CUB
        cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_expansions);
        cudaDeviceSynchronize();

        // Filter and count valid successors (f_cost < 1e8f)
        int candidate_count = std::min(num_expansions, MAX_BEAM_SIZE);
        std::vector<float> top_keys(candidate_count);
        cudaMemcpy(top_keys.data(), d_keys_out, candidate_count * sizeof(float), cudaMemcpyDeviceToHost);

        int valid_count = 0;
        while (valid_count < candidate_count && top_keys[valid_count] < 1e8f) {
            valid_count++;
        }

        if (valid_count == 0) {
            printf("[CUDA] Dead end reached at step %d (all %d expansions exceeded delta or collided)\n", step, num_expansions);
            break;
        }

        int next_beam_size = valid_count;
        
        // Extract top valid K on GPU
        int ext_blocks = (next_beam_size + threadsPerBlock - 1) / threadsPerBlock;
        extract_top_kernel<<<ext_blocks, threadsPerBlock>>>(
            next_beam_size, d_successors, d_vals_out, 
            d_current_beam, d_global_nodes, global_node_count
        );
        cudaDeviceSynchronize();

        // Check if goal reached by downloading top node (only 1 node download for checking termination)
        cudaMemcpy(&best_node, &d_current_beam[0], sizeof(Node), cudaMemcpyDeviceToHost);
        float dist = sqrt(pow(best_node.x - goal_x, 2) + pow(best_node.y - goal_y, 2));
        final_dist = dist;
        
        printf("Step %2d | Expanded: %8d | Gap-Pass: %7d (%5.2f%%) | Collision-Free: %7d (%5.2f%%) | Beam-Kept: %5d (%6.3f%%) | BestDist: %.3fm | Cost: %.3f\n",
               step, num_expansions,
               h_stats[0], (h_stats[0] * 100.0f) / num_expansions,
               h_stats[1], (h_stats[1] * 100.0f) / num_expansions,
               next_beam_size, (next_beam_size * 100.0f) / num_expansions,
               dist, best_node.cost);


        current_beam_size = next_beam_size;
        global_node_count += next_beam_size;

        if (dist < 0.5f) {
            found = true;
            printf("[CUDA] GOAL REACHED!\n");
            
            // Backtrack path
            std::vector<Node> all_nodes(global_node_count);
            cudaMemcpy(all_nodes.data(), d_global_nodes, global_node_count * sizeof(Node), cudaMemcpyDeviceToHost);
            int curr = global_node_count - next_beam_size;
            printf(">>> [Reconstructed Path (Goal -> Start)] <<<\n");
            int path_len = 0;
            int total_long = 0;
            int total_short = 0;
            std::vector<int> rev_prims;
            while (curr >= 0 && curr < global_node_count) {
                Node n = all_nodes[curr];
                if (curr == 0) {
                    printf("  Node %d [START]: (x=%.3f, y=%.3f, th=%.3f, v=%.3f, w=%.3f), cost=%.3f\n",
                           path_len++, n.x, n.y, n.theta, n.v, n.w, n.cost);
                    break;
                }
                int p_idx = n.prim_idx;
                rev_prims.push_back(p_idx);
                int p_len = (p_idx >= 0 && p_idx < num_primitives) ? prim_lens[p_idx] : 0;
                bool is_l = (p_len > 15);
                if (is_l) total_long++; else total_short++;
                printf("  Node %d [id=%d, p=%d, prim=%d, len=%d (%s)]: (x=%.3f, y=%.3f, th=%.3f, v=%.3f, w=%.3f), cost=%.3f\n",
                       path_len++, curr, n.parent_idx, p_idx, p_len, is_l ? "LONG" : "SHORT",
                       n.x, n.y, n.theta, n.v, n.w, n.cost);
                curr = n.parent_idx;
            }
            if (out_path_prims) {
                std::reverse(rev_prims.begin(), rev_prims.end());
                *out_path_prims = rev_prims;
            }
            printf(">>> Primitive Composition: Total=%d, Long=%d, Short=%d <<<\n",
                   total_long + total_short, total_long, total_short);
            break;
        }
    }

    auto t_search_end = std::chrono::high_resolution_clock::now();
    double search_ms = std::chrono::duration<double, std::milli>(t_search_end - t_search_start).count();

    // Free memory
    cudaFree(d_prim_states); cudaFree(d_prim_costs); cudaFree(d_prim_starts); cudaFree(d_prim_ends);
    cudaFree(d_current_beam); cudaFree(d_successors); cudaFree(d_global_nodes);
    cudaFree(d_keys_in); cudaFree(d_keys_out); cudaFree(d_vals_in); cudaFree(d_vals_out);
    cudaFree(d_temp_storage);
    cudaFree(d_stats);


    auto t_total_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
    
    printf("========================================\n");
    printf(">>> [GPU DB-A* BEAM SEARCH SUMMARY] <<<\n");
    printf("  Status:               %s\n", found ? "GOAL REACHED" : "TERMINATED");
    printf("  Steps Completed:      %d\n", finished_step);
    printf("  Nodes Explored:       %d\n", global_node_count);
    printf("  Best Distance to Goal:%.4f m\n", final_dist);
    printf("  Final Cost (gScore):  %.4f\n", best_node.cost);
    printf("  GPU Search Time:      %.3f ms (%.4f s)\n", search_ms, search_ms / 1000.0);
    printf("  Total Time (incl IO): %.3f ms (%.4f s)\n", total_ms, total_ms / 1000.0);
    printf("========================================\n");
}

} // namespace dynoplan
