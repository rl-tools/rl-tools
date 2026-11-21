#pragma once

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace rl_tools{
    template<typename DATASET, auto N_SCENES, typename DEVICE>
    auto select_catalog_scenes(DEVICE& device, std::string& dataset_name){
        utils::assert_exit(device, N_SCENES <= DATASET::NUM_SCENES, "the scene catalog has fewer scenes than requested");
        typename DATASET::Corpus corpus;
        enumerate(device, DATASET{}, corpus);
        dataset_name = DATASET::NAME;
        std::cout << "Selected first " << N_SCENES << " scenes from " << DATASET::NAME << std::endl;
        return std::vector<std::string>(corpus.references.begin(), corpus.references.begin() + N_SCENES);
    }

    // the first N_SCENES scenes of a catalog (procthor_train_200 by default, or hssd_train_125), of a directory of GLBs in numeric order, or one GLB replicated
    template<auto N_SCENES, typename DEVICE>
    auto resolve_training_scenes(DEVICE& device, const char* scene_arg, std::string& dataset_name){
        using TI = decltype(N_SCENES);
        std::vector<std::string> scene_paths;
        if(scene_arg == nullptr || std::string(scene_arg) == hyperlux::datasets::procthor::Train200::NAME){
            scene_paths = select_catalog_scenes<hyperlux::datasets::procthor::Train200, N_SCENES>(device, dataset_name);
        } else if(std::string(scene_arg) == hyperlux::datasets::hssd::Train125::NAME){
            scene_paths = select_catalog_scenes<hyperlux::datasets::hssd::Train125, N_SCENES>(device, dataset_name);
        } else if(std::filesystem::is_directory(scene_arg)){
            std::vector<std::string> all_glbs;
            for(auto& entry : std::filesystem::directory_iterator(scene_arg)){
                if(entry.path().extension() == ".glb"){
                    all_glbs.push_back(entry.path().string());
                }
            }
            std::sort(all_glbs.begin(), all_glbs.end(), [](const std::string& a, const std::string& b){
                auto extract_number = [](const std::string& path) -> int {
                    auto filename = std::filesystem::path(path).stem().string();
                    auto pos = filename.rfind('-');
                    if(pos != std::string::npos){
                        try{
                            return std::stoi(filename.substr(pos + 1));
                        }
                        catch(...){}
                    }
                    return 0;
                };
                return extract_number(a) < extract_number(b);
            });
            if(static_cast<TI>(all_glbs.size()) < N_SCENES){
                std::cerr << "Need at least " << N_SCENES << " GLB scenes, found " << all_glbs.size() << std::endl;
                utils::assert_exit(device, false, "Not enough GLB scenes");
            }
            for(TI i = 0; i < N_SCENES; i++){
                scene_paths.push_back(all_glbs[i]);
            }
            std::cout << "Selected " << scene_paths.size() << " scenes from " << scene_arg << std::endl;
        } else {
            scene_paths.resize(N_SCENES, scene_arg);
            std::cout << "Replicating single scene across " << N_SCENES << " renderers: " << scene_arg << std::endl;
        }

        return scene_paths;
    }
}
