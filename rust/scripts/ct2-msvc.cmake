# cmake-rs 0.1.58 copies common flags into CMAKE_{C,CXX}_FLAGS_RELEASE
# for MSVC. Restore the usual speed optimization for static CT2 and Ruy.
# Leave other CMake projects and configurations alone.
if(CMAKE_CURRENT_SOURCE_DIR MATCHES "/CTranslate2$" AND CMAKE_GENERATOR MATCHES "Visual Studio")
    foreach(lang C CXX)
        if(NOT CMAKE_${lang}_FLAGS_RELEASE MATCHES "[-/]O[0-9sx]")
            string(APPEND CMAKE_${lang}_FLAGS_RELEASE " /O2 /DNDEBUG")
        endif()
    endforeach()
endif()

# Hook only the top-level CT2 project, after it has declared the Ruy targets.
if(CMAKE_CURRENT_SOURCE_DIR MATCHES "/CTranslate2$" AND CMAKE_GENERATOR MATCHES "Visual Studio")
    set(CMAKE_PROJECT_ctranslate2_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/ct2-ruy.cmake")
endif()
