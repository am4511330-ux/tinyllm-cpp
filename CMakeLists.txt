cmake_minimum_required(VERSION 3.20)

project(tinyllm LANGUAGES CXX)

option(TINYLLM_ENABLE_CUDA "Build the optional NVIDIA CUDA backend" OFF)
option(TINYLLM_ENABLE_VULKAN "Build the optional cross-platform Vulkan backend" OFF)

add_library(tinyllm_core
    src/vulkan_probe.cpp
    src/compute.cpp
    src/dataset.cpp
    src/model.cpp
    src/tokenizer.cpp
    src/trainer.cpp
)
target_include_directories(tinyllm_core PUBLIC include)
target_compile_features(tinyllm_core PUBLIC cxx_std_17)

if(TINYLLM_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_sources(tinyllm_core PRIVATE src/cuda_linear.cu)
        target_include_directories(tinyllm_core PRIVATE src)
        target_compile_definitions(tinyllm_core PUBLIC TINYLLM_WITH_CUDA=1)
        target_link_libraries(tinyllm_core PRIVATE CUDA::cudart)
        set_target_properties(tinyllm_core PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED YES
        )
        message(STATUS "TinyLLM CUDA backend enabled")
    else()
        message(STATUS "CUDA compiler not found; building CPU fallback")
    endif()
endif()

if(TINYLLM_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    find_program(GLSLC_EXECUTABLE glslc
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    )
    if(Vulkan_FOUND AND GLSLC_EXECUTABLE)
        target_sources(tinyllm_core PRIVATE src/vulkan_linear.cpp)
        add_custom_command(
            OUTPUT "${CMAKE_BINARY_DIR}/vulkan_linear.spv"
            COMMAND "${GLSLC_EXECUTABLE}"
                "${CMAKE_SOURCE_DIR}/src/vulkan_linear.comp"
                "-o" "${CMAKE_BINARY_DIR}/vulkan_linear.spv"
            DEPENDS "${CMAKE_SOURCE_DIR}/src/vulkan_linear.comp"
            COMMENT "Compiling Vulkan linear compute shader"
            VERBATIM
        )
        add_custom_target(tinyllm_vulkan_shader
            DEPENDS "${CMAKE_BINARY_DIR}/vulkan_linear.spv"
        )
        add_dependencies(tinyllm_core tinyllm_vulkan_shader)
        configure_file(
            "${CMAKE_SOURCE_DIR}/src/vulkan_linear.comp"
            "${CMAKE_BINARY_DIR}/vulkan_linear.comp"
            COPYONLY
        )
        target_link_libraries(tinyllm_core PRIVATE Vulkan::Vulkan)
        target_compile_definitions(tinyllm_core PUBLIC TINYLLM_WITH_VULKAN=1)
        message(STATUS "TinyLLM Vulkan compute backend enabled")
    else()
        message(STATUS "Vulkan SDK/glslc not found; CPU fallback remains enabled")
    endif()
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(tinyllm_core PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(tinyllm_core PUBLIC TINYLLM_WITH_OPENMP=1)
endif()

if(MSVC)
    target_compile_options(tinyllm_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    )
else()
    target_compile_options(tinyllm_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    )
endif()

add_executable(tinyllm src/main.cpp)
target_link_libraries(tinyllm PRIVATE tinyllm_core)

if(TINYLLM_ENABLE_VULKAN)
    add_custom_command(
        TARGET tinyllm
        POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_BINARY_DIR}/vulkan_linear.spv"
            "$<TARGET_FILE_DIR:tinyllm>/vulkan_linear.spv"
    )
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(tinyllm_tests tests/model_tests.cpp)
    target_link_libraries(tinyllm_tests PRIVATE tinyllm_core)
    add_test(NAME tinyllm_core_tests COMMAND tinyllm_tests)
endif()
