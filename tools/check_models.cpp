// Use the production reader to check metadata without starting HIP.
#include <iostream>
#include "engram_storage.hpp"

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        flash::Model main_model(argv[1]);
        if(main_model.compact()){
            flash::EngramStorage table;
            table.open_path(main_model.engram_path.c_str());
            std::cout << "Native core, dense and Engram headers passed\n";
        }
        flash::Model draft(argv[2], flash::Model::Role::DSpark);
        std::cout << "Main and DSpark metadata passed the worker's model reader\n";
    } catch (const std::exception& error) {
        std::cerr << "Checkpoint error: " << error.what() << '\n';
        return 1;
    }
}
