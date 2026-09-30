#include "dynobench/motions.hpp"
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <yaml-cpp/yaml.h>

using namespace dynobench;

struct MatchResult {
    int prim_id;
    int len;
    bool is_long;
    bool is_full;
};

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <prims_bin> <traj_yaml> <strategy: long|mixed|short|small>\n";
        return 1;
    }

    std::string prims_bin = argv[1];
    std::string traj_yaml = argv[2];
    std::string strategy = argv[3];

    Trajectories prims;
    try {
        prims.load_file_boost(prims_bin.c_str());
    } catch (const std::exception& e) {
        std::cerr << "Error loading prims_bin: " << e.what() << "\n";
        return 1;
    }

    YAML::Node traj_node;
    try {
        traj_node = YAML::LoadFile(traj_yaml);
    } catch (const std::exception& e) {
        std::cerr << "Error loading traj_yaml: " << e.what() << "\n";
        return 1;
    }

    if (!traj_node["actions"] || !traj_node["actions"].IsSequence()) {
        std::cerr << "No actions in traj_yaml\n";
        return 1;
    }

    std::vector<std::vector<double>> traj_actions;
    for (const auto& a : traj_node["actions"]) {
        std::vector<double> act;
        for (const auto& val : a) {
            act.push_back(val.as<double>());
        }
        traj_actions.push_back(act);
    }

    size_t curr_idx = 0;
    std::vector<MatchResult> matches;

    while (curr_idx < traj_actions.size()) {
        bool found = false;
        // 1. Try full match
        for (size_t p = 0; p < prims.data.size(); ++p) {
            const auto& p_actions = prims.data[p].actions;
            size_t L = p_actions.size();
            if (curr_idx + L <= traj_actions.size()) {
                bool ok = true;
                for (size_t k = 0; k < L; ++k) {
                    for (size_t d = 0; d < p_actions[k].size(); ++d) {
                        if (std::abs(traj_actions[curr_idx + k][d] - p_actions[k](d)) > 1e-4) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                }
                if (ok) {
                    bool is_l = (strategy == "long") ? true :
                                ((strategy == "short" || strategy == "small")) ? false :
                                (p % 2 == 0);
                    matches.push_back({(int)p, (int)L, is_l, true});
                    curr_idx += L;
                    found = true;
                    break;
                }
            }
        }

        if (!found) {
            // 2. Try prefix match (stopped at intermediate state)
            int best_p = -1;
            int best_k = -1;
            for (size_t p = 0; p < prims.data.size(); ++p) {
                const auto& p_actions = prims.data[p].actions;
                size_t max_k = std::min(p_actions.size(), traj_actions.size() - curr_idx);
                for (int k = (int)max_k; k > best_k; --k) {
                    bool ok = true;
                    for (int j = 0; j < k; ++j) {
                        for (size_t d = 0; d < p_actions[j].size(); ++d) {
                            if (std::abs(traj_actions[curr_idx + j][d] - p_actions[j](d)) > 1e-4) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) break;
                    }
                    if (ok) {
                        best_p = (int)p;
                        best_k = k;
                        break;
                    }
                }
            }

            if (best_k > 0) {
                bool is_l = (strategy == "long") ? true :
                            ((strategy == "short" || strategy == "small")) ? false :
                            (best_p % 2 == 0);
                matches.push_back({best_p, best_k, is_l, false});
                curr_idx += best_k;
            } else {
                std::cerr << "Failed to match action at index " << curr_idx << "\n";
                break;
            }
        }
    }

    int total_cnt = (int)matches.size();
    int long_cnt = 0;
    int short_cnt = 0;
    for (const auto& m : matches) {
        if (m.is_long) long_cnt++;
        else short_cnt++;
    }

    double short_ratio = total_cnt > 0 ? (100.0 * short_cnt / total_cnt) : 0.0;

    std::cout << "{\"total\": " << total_cnt
              << ", \"long\": " << long_cnt
              << ", \"short\": " << short_cnt
              << ", \"short_ratio\": " << short_ratio
              << ", \"matched_all\": " << (curr_idx == traj_actions.size() ? "true" : "false")
              << "}\n";

    return 0;
}
