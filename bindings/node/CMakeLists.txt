cmake_minimum_required(VERSION 3.20)

find_path(NODE_API_INCLUDE_DIR node_api.h
    PATHS /usr/include/node /usr/local/include/node
)

if (NODE_API_INCLUDE_DIR)
    add_library(assistvoxflow_node SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/src/avf_napi.c"
    )
    set_target_properties(assistvoxflow_node PROPERTIES
        PREFIX ""
        SUFFIX ".node"
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
    )
    target_include_directories(assistvoxflow_node PRIVATE
        "${NODE_API_INCLUDE_DIR}"
        "${CMAKE_SOURCE_DIR}/include"
    )
    target_link_libraries(assistvoxflow_node PRIVATE assistvoxflow)
    if (WIN32)
        find_library(NODE_API_LIBRARY NAMES node REQUIRED)
        target_link_libraries(assistvoxflow_node PRIVATE "${NODE_API_LIBRARY}")
    elseif (APPLE)
        set_target_properties(assistvoxflow_node PROPERTIES
            LINK_FLAGS "-undefined dynamic_lookup"
        )
    endif()
else()
    message(FATAL_ERROR "Node-API headers not found. Set NODE_API_INCLUDE_DIR or disable AVF_ENABLE_NODE_BINDING.")
endif()
