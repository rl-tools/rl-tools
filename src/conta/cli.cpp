#include <conta/conta.h>

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv){
    std::string command = argc > 1 ? argv[1] : "";
    if(command != "download" || argc < 3){
        bool help = command == "-h" || command == "--help";
        std::ostream& output = help ? std::cout : std::cerr;
        output << "usage: conta download <sha1|conta:sha1>..." << std::endl;
        output << "Resolves content-addressed blobs to local filesystem paths (downloading into the cache through the conta index if required) and prints one path per line." << std::endl;
        output << "Environment: CONTA_CACHE (cache directory), CONTA_SEARCH_PATH (additional read-only directories, each also searched in its data/ and */data/ subdirectories, ':' separated on Unix or ';' on Windows), CONTA_SHARDS (whitespace-separated directories, file://, http(s):// or huggingface:// locations tried before the index, appending /<sha1> unless they contain {sha1}), HF_TOKEN/HF_ENDPOINT (Hugging Face access)." << std::endl;
        if(command == "search" || command == "index"){
            std::cerr << "conta " << command << " is part of the Python conta package (pip install conta)." << std::endl;
        }
        else if(!command.empty() && command != "download" && !help){
            std::cerr << "conta: unknown command \"" << conta::detail::printable(command) << "\"; blobs are resolved with \"conta download <sha1>\"" << std::endl;
        }
        return help ? 0 : 1;
    }
    std::vector<std::string> hashes(argv + 2, argv + argc);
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
