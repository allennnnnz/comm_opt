// C ABI for TurboMind's existing registered-input CUDA IPC collective.
#include <cuda_runtime_api.h>

#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include "src/turbomind/comm/device_comm.h"
#include "src/turbomind/comm/host_comm.h"

namespace {
using turbomind::comm::CreateDeviceCommunicator;
using turbomind::comm::CreateHostGroupId;
using turbomind::comm::DeviceComm;
using turbomind::comm::HostComm;

struct Session {
    HostComm host;
    DeviceComm device;
    void* input;
};

thread_local std::string last_error;

template<class F>
int run_checked(F&& callback)
{
    try {
        callback();
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    } catch (...) {
        last_error = "unknown TurboMind error";
        return 1;
    }
}
}  // namespace

extern "C" const char* m24_lmd_error()
{
    return last_error.c_str();
}

extern "C" int m24_lmd_group_id(char* buffer, size_t capacity)
{
    return run_checked([&] {
        auto id = CreateHostGroupId("gloo");
        id->Initialize();
        std::ostringstream stream;
        id->Export(stream);
        const auto encoded = stream.str();
        if (encoded.empty() || encoded.size() >= capacity) {
            throw std::runtime_error("invalid TurboMind rendezvous identifier");
        }
        std::memcpy(buffer, encoded.c_str(), encoded.size() + 1);
    });
}

extern "C" int m24_lmd_create(const char* id, int world, int rank, size_t bytes, void** handle, void** input)
{
    return run_checked([&] {
        auto group = CreateHostGroupId("gloo");
        std::istringstream stream{id};
        group->Import(stream);
        auto host = group->CreateCommunicator(world, rank);
        if (host->is_same_process()) {
            throw std::runtime_error("TurboMind Gloo support is required for one process per rank");
        }
        auto device = CreateDeviceCommunicator("cuda-ipc", world, rank, host);
        auto* buffer = device->Allocate(bytes);
        try {
            device->Register(buffer, bytes);
        } catch (...) {
            device->Free(buffer);
            throw;
        }
        auto session = std::make_unique<Session>(Session{std::move(host), std::move(device), buffer});
        *input = buffer;
        *handle = session.release();
    });
}

extern "C" int m24_lmd_reduce(void* handle, void* residual, const void* gamma, int hidden, int tokens,
                              float eps, cudaStream_t stream)
{
    return run_checked([&] {
        auto& session = *static_cast<Session*>(handle);
        session.device->AllreduceResidualBiasRMSnorm(session.input, residual, nullptr, gamma, eps, false,
                                                    hidden, tokens, turbomind::kBfloat16, 0, stream);
        if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    });
}

extern "C" int m24_lmd_destroy(void* handle)
{
    return run_checked([&] {
        std::unique_ptr<Session> session{static_cast<Session*>(handle)};
        session->device->Deregister(session->input);
        session->device->Free(session->input);
    });
}
