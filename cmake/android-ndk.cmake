# Toolchain file for the android-arm64 preset: finds an Android NDK and hands
# over to its android.toolchain.cmake.
#
# Search order: $ANDROID_NDK, $ANDROID_NDK_HOME, $ANDROID_NDK_ROOT, $NDK_ROOT,
# then the ndk/ directory of the usual SDK locations (r27 preferred, otherwise
# the newest installed NDK).

set(_fenrir_ndk_candidates
    "$ENV{ANDROID_NDK}"
    "$ENV{ANDROID_NDK_HOME}"
    "$ENV{ANDROID_NDK_ROOT}"
    "$ENV{NDK_ROOT}")

foreach(_sdk
        "$ENV{ANDROID_HOME}"
        "$ENV{ANDROID_SDK_ROOT}"
        "$ENV{HOME}/Library/Android/sdk"
        "$ENV{HOME}/Android/Sdk"
        "/opt/homebrew/share/android-commandlinetools"
        "/usr/local/share/android-commandlinetools"
        "/opt/android-sdk")
    if(_sdk AND IS_DIRECTORY "${_sdk}/ndk")
        foreach(_pattern "27.*" "*")
            file(GLOB _versions LIST_DIRECTORIES true "${_sdk}/ndk/${_pattern}")
            list(SORT _versions COMPARE NATURAL ORDER DESCENDING)
            list(APPEND _fenrir_ndk_candidates ${_versions})
        endforeach()
    endif()
endforeach()

set(_fenrir_ndk "")
foreach(_candidate IN LISTS _fenrir_ndk_candidates)
    if(_candidate AND EXISTS "${_candidate}/build/cmake/android.toolchain.cmake")
        set(_fenrir_ndk "${_candidate}")
        break()
    endif()
endforeach()

if(NOT _fenrir_ndk)
    message(FATAL_ERROR
        "Android NDK not found. Install NDK r27 (sdkmanager \"ndk;27.1.12297006\") "
        "or point ANDROID_NDK at it, e.g. ANDROID_NDK=/path/to/ndk/27.1.12297006")
endif()

include("${_fenrir_ndk}/build/cmake/android.toolchain.cmake")
