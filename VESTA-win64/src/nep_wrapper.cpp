#include "nepcpu/nep.h"
#include <vector>
#include <string>
#include <iostream>

extern "C" {
    void* nep_new(const char* filename, int len) {
        std::string s(filename, len);
        size_t last = s.find_last_not_of(' ');
        if (last != std::string::npos) s = s.substr(0, last + 1);
        
        if (!s.empty() && s.back() == '\0') s.pop_back();

        try {
            return new NEP(s);
        } catch (const std::exception& e) {
            std::cerr << "Error initializing NEP: " << e.what() << std::endl;
            return nullptr;
        }
    }

    void nep_delete(void* ptr) {
        if (ptr) delete static_cast<NEP*>(ptr);
    }

    void nep_compute(void* ptr, int n_atoms, int* type, double* box, double* position, 
                     double* potential, double* force, double* virial) {
        NEP* nep = static_cast<NEP*>(ptr);
        if (!nep) return;
        
        static thread_local std::vector<int> type_vec;
        static thread_local std::vector<double> box_vec;
        static thread_local std::vector<double> pos_vec;
        static thread_local std::vector<double> pot_vec;
        static thread_local std::vector<double> force_vec;
        static thread_local std::vector<double> virial_vec;

        type_vec.assign(type, type + n_atoms);
        box_vec.assign(box, box + 9);
        pos_vec.assign(position, position + 3 * n_atoms);
        pot_vec.resize(n_atoms);
        force_vec.resize(3 * n_atoms);
        virial_vec.resize(9 * n_atoms);

        nep->compute(type_vec, box_vec, pos_vec, pot_vec, force_vec, virial_vec);

        for (int i = 0; i < n_atoms; ++i) potential[i] = pot_vec[i];
        for (int i = 0; i < 3 * n_atoms; ++i) force[i] = force_vec[i];
        for (int i = 0; i < 9 * n_atoms; ++i) virial[i] = virial_vec[i];
    }
}
