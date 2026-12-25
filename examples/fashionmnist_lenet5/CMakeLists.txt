cmake_minimum_required(VERSION 3.12 FATAL_ERROR)
project(fashionmnist_lenet5)

# USER flags (change here) ################################################
# Threads: one for every core. The results do not depend on their number
cmake_host_system_information(RESULT CORES QUERY NUMBER_OF_PHYSICAL_CORES)
if(CORES LESS 1)
	set(CORES 1)
endif()
set(LL_THREADS ${CORES} CACHE STRING "Threads of a layer")
add_definitions(-D LL_THREADS=${LL_THREADS})
add_definitions(-D HL_THREADS=1)

# Quire mode (0 = disabled, 1 = old standard, 2 = new standard)
add_definitions(-D QUIRE_MODE=1)

# Underflow mode (0 = disabled, -1 = round, 1 = underflows <minpos/2^1, 2 = underflow <minpos/2^2, ...)
add_definitions(-D UNDERFLOW_MODE=0)

# Build for the processor of this computer, with every vector instruction that it has. The program may not run on
# another one. OFF: for any processor of this kind. AVX2 is used even then, if the program finds it when it runs
option(NATIVE "Build for the processor of this computer" ON)
###########################################################################

if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()

# Optimization flags ######################################################
if(NATIVE)
	include(CheckCXXCompilerFlag)
	check_cxx_compiler_flag("-march=native" COMPILER_HAS_NATIVE_FLAG)
	if(COMPILER_HAS_NATIVE_FLAG)
		set(EXTRA_C_FLAGS "${EXTRA_C_FLAGS} -march=native")
	else()
		check_cxx_compiler_flag("-mcpu=native" COMPILER_HAS_NATIVE_CPU_FLAG)
		if(COMPILER_HAS_NATIVE_CPU_FLAG)
			set(EXTRA_C_FLAGS "${EXTRA_C_FLAGS} -mcpu=native")
		endif()
	endif()
endif()

find_package (Threads)
###########################################################################

# Compile flags ###########################################################
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -pedantic ${EXTRA_C_FLAGS}")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_FLAGS_DEBUG "-O1 -g -pg")
SET(CMAKE_EXE_LINKER_FLAGS_DEBUG "${CMAKE_EXE_LINKER_FLAGS_DEBUG} -pg")
SET(CMAKE_SHARED_LINKER_FLAGS_DEBUG "${CMAKE_SHARED_LINKER_FLAGS_DEBUG} -pg")
###########################################################################

# PyTorch (LibTorch) ######################################################
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_definitions(-D USING_PYTORCH)
###########################################################################

# Set source and include folder ###########################################
set(SRC_FOLDER "${CMAKE_CURRENT_LIST_DIR}/src")
set(HEADER_FOLDER "${CMAKE_CURRENT_LIST_DIR}/include")
include_directories("${HEADER_FOLDER}")
###########################################################################

# Include universal (posits) ##############################################
# Its root folder. Another copy: cmake -D UNIVERSAL_DIR=/path/to/universal
set(UNIVERSAL_DIR "${CMAKE_CURRENT_LIST_DIR}/../../include/universal" CACHE PATH "Root folder of the posit library")
include_directories("${UNIVERSAL_DIR}/include/sw")
###########################################################################

# Include PositNN (PyTorch for posits) ####################################
include_directories("${CMAKE_CURRENT_LIST_DIR}/../../include")
###########################################################################

# Setup executables #######################################################
add_executable(train_float ${SRC_FOLDER}/train_float.cpp)
target_link_libraries(train_float ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(train_float "${TORCH_LIBRARIES}")
set_property(TARGET train_float PROPERTY CXX_STANDARD 20)

add_executable(train_posit ${SRC_FOLDER}/train_posit.cpp)
target_link_libraries(train_posit ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(train_posit "${TORCH_LIBRARIES}")
set_property(TARGET train_posit PROPERTY CXX_STANDARD 20)

add_executable(test_posit ${SRC_FOLDER}/test_posit.cpp)
target_link_libraries(test_posit ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(test_posit "${TORCH_LIBRARIES}")
set_property(TARGET test_posit PROPERTY CXX_STANDARD 20)
###########################################################################
