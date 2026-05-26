.SUFFIXES: .f90

CXX = g++
CXXFLAGS = -O3 -std=c++14 

FC = gfortran
FFLAGS = -O3 -Wall -march=native -funroll-loops -J. -I.
FCL = $(FC)

LDFLAGS = -L. -lstdc++ -O3

NEP_OBJS = nep.o neighbor_nep.o ewald_nep.o nep_wrapper.o

NEPBV_OBJS = nep_calc.o grid.o path.o readinp.o output.o nepbv.o

default: nepbv

all: nepbv

nepbv: $(NEPBV_OBJS) $(NEP_OBJS)
	$(FCL) $(FFLAGS) -o nepbv $(NEPBV_OBJS) $(NEP_OBJS) $(LDFLAGS)

%.o: %.f90
	$(FC) $(FFLAGS) -c $< -o $@

grid.o grid.mod: grid.f90
	$(FC) $(FFLAGS) -c $< -o grid.o

nep_calc.o nep_calc.mod: nep_calc.f90
	$(FC) $(FFLAGS) -c $< -o nep_calc.o

path.o path.mod: path.f90
	$(FC) $(FFLAGS) -c $< -o path.o

readinp.o readinp.mod: readinp.f90
	$(FC) $(FFLAGS) -c $< -o readinp.o

output.o output.mod: output.f90
	$(FC) $(FFLAGS) -c $< -o output.o

nepbv.o: nepbv.f90 nep_calc.o grid.o path.o readinp.o output.o grid.mod nep_calc.mod path.mod readinp.mod output.mod
	$(FC) $(FFLAGS) -c $< -o $@

nep.o: nepcpu/nep.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

neighbor_nep.o: nepcpu/neighbor_nep.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

ewald_nep.o: nepcpu/ewald_nep.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

nep_wrapper.o: nep_wrapper.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	powershell -NoProfile -Command "Remove-Item -Force -ErrorAction SilentlyContinue *.o,*.mod"

.PHONY: default all clean
