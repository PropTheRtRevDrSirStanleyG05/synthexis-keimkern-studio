# This toolchain is loaded only for x86_64-pc-windows-gnu. Explicitly select
# MinGW because supplying a custom toolchain file disables CMake's automatic
# cross-target defaults in llama-cpp-sys-2.
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
if(CMAKE_HOST_WIN32)
  set(CMAKE_C_COMPILER gcc)
  set(CMAKE_CXX_COMPILER g++)
  set(CMAKE_RC_COMPILER windres)
else()
  set(CMAKE_C_COMPILER x86_64-w64-mingw32-gcc)
  set(CMAKE_CXX_COMPILER x86_64-w64-mingw32-g++)
  set(CMAKE_RC_COMPILER x86_64-w64-mingw32-windres)
endif()
# Some MinGW headers omit THREAD_POWER_THROTTLING_STATE. llama.cpp uses it
# only in ggml-cpu.c when _WIN32_WINNT >= 0x0602. Keep that C translation
# unit below the guard so only the optional scheduling optimization is
# omitted; retain MinGW's Windows 10 API level for C++ dependencies such as
# cpp-httplib, which requires Windows 10.
if(NOT CMAKE_C_FLAGS MATCHES "_WIN32_WINNT=0x0601")
  string(APPEND CMAKE_C_FLAGS " -D_WIN32_WINNT=0x0601")
endif()
