#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>

#include "dynobench/general_utils.hpp"
#include "dynoplan/dbastar/options.hpp"
#include "dynoplan/dbastar/dbastar.hpp"
#include "dynoplan/ompl/robots.h"
#include "dynobench/robot_models.hpp"

#include "dynoplan/dbastar/gpu_search.cuh"

using namespace dynoplan;

int main(int argc, char *argv[]) {
    std::cout << "--- C++ GPU dbastar Planner ---" << std::endl;
    
    std::string env_file = "../../data/envs/jackal/barn0.yaml";
    std::string models_base_path = "../../data/models/";
    std::string primitives_file = "../../data/primitives/mixed/jackal_primitives_5000_mixed.bin";
    std::string out_file = "";
    float delta = 0.8f;
    float alpha = 0.5f;
    float cost_delta_factor = 1.0f;
    int max_motions = 1000000;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--delta" && i + 1 < argc) {
            delta = std::stof(argv[++i]);
        } else if (arg == "--alpha" && i + 1 < argc) {
            alpha = std::stof(argv[++i]);
        } else if (arg == "--cost_delta_factor" && i + 1 < argc) {
            cost_delta_factor = std::stof(argv[++i]);
        } else if (arg == "--env_file" && i + 1 < argc) {
            env_file = argv[++i];
        } else if (arg == "--motionsFile" && i + 1 < argc) {
            primitives_file = argv[++i];
        } else if (arg == "--models_base_path" && i + 1 < argc) {
            models_base_path = argv[++i];
        } else if (arg == "--max_motions" && i + 1 < argc) {
            max_motions = std::stoi(argv[++i]);
        } else if (arg == "--outFile" && i + 1 < argc) {
            out_file = argv[++i];
        }
    }
    
    std::cout << "Loading problem..." << std::endl;
    dynobench::Problem problem(env_file.c_str());
    problem.models_base_path = models_base_path;
    
    std::cout << "Loading robot model..." << std::endl;
    std::shared_ptr<dynobench::Model_robot> robot = dynobench::robot_factory(
        (problem.models_base_path + problem.robotType + ".yaml").c_str(),
        problem.p_lb, problem.p_ub);

    std::cout << "Loading primitives..." << std::endl;
    std::vector<Motion> motions;
    load_motion_primitives_new(
        primitives_file, *robot, motions, max_motions,
        false, false, false);
        
    std::cout << "Loaded " << motions.size() << " primitives." << std::endl;
    
    // Flatten obstacles
    std::vector<float> obs_flat;
    for (const auto& obs : problem.obstacles) {
        obs_flat.push_back(obs.center(0));
        obs_flat.push_back(obs.center(1));
        obs_flat.push_back(obs.size(0));
        obs_flat.push_back(obs.size(1));
    }
    
    // Flatten start/goal
    float start_arr[5] = {(float)problem.start(0), (float)problem.start(1), (float)problem.start(2), (float)problem.start(3), (float)problem.start(4)};
    float goal_arr[5] = {(float)problem.goal(0), (float)problem.goal(1), (float)problem.goal(2), (float)problem.goal(3), (float)problem.goal(4)};
    
    // Flatten primitives (normalize SE2)
    int num_primitives = motions.size();
    int max_length = 0;
    for (const auto& m : motions) {
        if (m.traj.states.size() > max_length) max_length = m.traj.states.size();
    }
    
    std::vector<float> prim_states(num_primitives * max_length * 5, 0.0f);
    std::vector<float> prim_costs(num_primitives, 0.0f);
    std::vector<float> prim_starts(num_primitives * 2, 0.0f);
    std::vector<float> prim_ends(num_primitives * 5, 0.0f);
    std::vector<int> prim_lens(num_primitives, 0);
    
    for (size_t i = 0; i < motions.size(); ++i) {
        const auto& m = motions[i];
        int len = m.traj.states.size();
        prim_lens[i] = len;
        prim_costs[i] = m.cost;
        
        auto s0 = m.traj.states[0];
        float x0 = s0(0), y0 = s0(1), th0 = s0(2);
        prim_starts[i * 2 + 0] = s0(3);
        prim_starts[i * 2 + 1] = s0(4);
        
        float cos0 = std::cos(-th0), sin0 = std::sin(-th0);
        
        for (int t = 0; t < max_length; ++t) {
            auto st = m.traj.states[std::min(t, len - 1)];
            float dx = st(0) - x0;
            float dy = st(1) - y0;
            float nx = dx * cos0 - dy * sin0;
            float ny = dx * sin0 + dy * cos0;
            float nth = st(2) - th0;
            
            int offset = i * max_length * 5 + t * 5;
            prim_states[offset + 0] = nx;
            prim_states[offset + 1] = ny;
            prim_states[offset + 2] = nth;
            prim_states[offset + 3] = st(3);
            prim_states[offset + 4] = st(4);
            
            if (t == len - 1) {
                prim_ends[i * 5 + 0] = nx;
                prim_ends[i * 5 + 1] = ny;
                prim_ends[i * 5 + 2] = nth;
                prim_ends[i * 5 + 3] = st(3);
                prim_ends[i * 5 + 4] = st(4);
            }
        }
    }

    std::vector<int> path_prims;
    dynoplan::launch_gpu_beam_search_flattened(
        num_primitives, max_length,
        prim_states.data(), prim_costs.data(), prim_starts.data(), prim_ends.data(), prim_lens.data(),
        start_arr, goal_arr,
        problem.obstacles.size(), obs_flat.data(),
        delta, alpha, cost_delta_factor,
        &path_prims
    );
    
    if (!out_file.empty() && !path_prims.empty()) {
        std::vector<std::vector<double>> full_states;
        std::vector<std::vector<double>> full_actions;
        double cur_x = problem.start(0);
        double cur_y = problem.start(1);
        double cur_th = problem.start(2);
        
        full_states.push_back({cur_x, cur_y, cur_th, problem.start(3), problem.start(4)});
        for (int p_idx : path_prims) {
            const auto& m = motions[p_idx];
            double p_x0 = m.traj.states[0](0);
            double p_y0 = m.traj.states[0](1);
            double p_th0 = m.traj.states[0](2);
            double cos_th = std::cos(cur_th);
            double sin_th = std::sin(cur_th);
            double cos0 = std::cos(-p_th0), sin0 = std::sin(-p_th0);
            
            for (size_t t = 1; t < m.traj.states.size(); ++t) {
                const auto& st = m.traj.states[t];
                double dx = st(0) - p_x0;
                double dy = st(1) - p_y0;
                double nx = dx * cos0 - dy * sin0;
                double ny = dx * sin0 + dy * cos0;
                double wx = cur_x + nx * cos_th - ny * sin_th;
                double wy = cur_y + nx * sin_th + ny * cos_th;
                double wth = cur_th + (st(2) - p_th0);
                while (wth > M_PI) wth -= 2 * M_PI;
                while (wth < -M_PI) wth += 2 * M_PI;
                full_states.push_back({wx, wy, wth, st(3), st(4)});
            }
            for (size_t t = 0; t < m.traj.actions.size(); ++t) {
                const auto& a = m.traj.actions[t];
                std::vector<double> act_vec;
                for (int d = 0; d < a.size(); ++d) act_vec.push_back(a(d));
                full_actions.push_back(act_vec);
            }
            const auto& send = m.traj.states.back();
            double dx = send(0) - p_x0;
            double dy = send(1) - p_y0;
            double nx = dx * cos0 - dy * sin0;
            double ny = dx * sin0 + dy * cos0;
            double next_x = cur_x + nx * cos_th - ny * sin_th;
            double next_y = cur_y + nx * sin_th + ny * cos_th;
            cur_th = cur_th + (send(2) - p_th0);
            while (cur_th > M_PI) cur_th -= 2 * M_PI;
            while (cur_th < -M_PI) cur_th += 2 * M_PI;
            cur_x = next_x;
            cur_y = next_y;
        }
        
        std::ofstream fout(out_file);
        fout << "states:\n";
        for (const auto& s : full_states) {
            fout << "  - [" << s[0] << ", " << s[1] << ", " << s[2] << ", " << s[3] << ", " << s[4] << "]\n";
        }
        fout << "actions:\n";
        for (const auto& a : full_actions) {
            fout << "  - [" << a[0] << ", " << a[1] << "]\n";
        }
        fout.close();
        std::cout << "[GPU Planner] Saved reconstructed trajectory to: " << out_file << " (" << full_states.size() << " states)\n";
    }
    
    return 0;
}
