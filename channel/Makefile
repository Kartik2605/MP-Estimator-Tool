# make GPU=cc70   V100          make GPU=cc89   RTX 6000 Ada
# make GPU=cc80   A100          make GPU=cc90   H100, H200
FC  = nvfortran
GPU = ccnative
FLAGS = -O3 -acc -gpu=$(GPU)
FILES = channel_fields channel_setup channel_kernels channel_main

all: fp64 fp32 amp smp

fp64: ; $(call build,-r8,SP_DP)
fp32: ; $(call build,,SP_DP)
amp:  ; $(call build,-r8,AMP)

# $(1) real size flag, $(2) source folder; each build has its own object folder
define build
	mkdir -p build/$@
	cd build/$@ && $(FC) $(FLAGS) $(1) -o ../../channel_$@ $(patsubst %,../../$(2)/%.F90,$(FILES))
endef

# SMP: the FP64 folder is compiled with -r8 and the FP32 folder without it, then both are linked with the main program
S = ../../SMP
smp:
	mkdir -p build/smp
	cd build/smp && $(FC) $(FLAGS) -c $(S)/smp_grid.F90
	cd build/smp && $(FC) $(FLAGS) -r8 -c $(S)/FP64/fields_fp64.F90 $(S)/FP64/setup_fp64.F90 $(S)/FP64/kernels_fp64.F90
	cd build/smp && $(FC) $(FLAGS)     -c $(S)/FP32/fields_fp32.F90 $(S)/FP32/setup_fp32.F90 $(S)/FP32/kernels_fp32.F90
	cd build/smp && $(FC) $(FLAGS) -c $(S)/smp_exchange.F90 $(S)/smp_main.F90
	cd build/smp && $(FC) $(FLAGS) -o ../../channel_smp *.o

clean: ; rm -rf build channel_fp64 channel_fp32 channel_amp channel_smp

.PHONY: all fp64 fp32 amp smp clean
