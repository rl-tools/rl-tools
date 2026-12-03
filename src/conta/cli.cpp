#include <conta/conta.h>

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv){
    if(argc < 2){
        std::cerr << "Usage: " << argv[0] << " <sha1|conta:sha1> [more hashes ...]" << std::endl;
        std::cerr << "Resolves content-addressed blobs to local filesystem paths (downloading into the cache through the conta index if required) and prints one path per line." << std::endl;
        std::cerr << "Environment: CONTA_CACHE (cache directory), CONTA_SEARCH_PATH (additional read-only directories, each also searched in its data/ and */data/ subdirectories, ':' separated on Unix or ';' on Windows), CONTA_SHARDS (whitespace-separated directories, file://, http(s):// or huggingface:// locations tried before the index, appending /<sha1> unless they contain {sha1}), HF_TOKEN/HF_ENDPOINT (Hugging Face access)." << std::endl;
        return 1;
    }
    std::vector<std::string> hashes(argv + 1, argv + argc);
    std::vector<std::string> paths;
    std::string error;
    if(!conta::resolve(hashes, paths, error)){
        std::cerr << error << std::endl;
        return 1;
    }
    for(const std::string& path: paths){
        std::cout << path << std::endl;
    }
    return 0;
}
