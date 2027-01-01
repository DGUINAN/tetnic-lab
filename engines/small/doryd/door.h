// The IPC door: a ZMQ ROUTER (msgpack frames) on 127.0.0.1 or a unix
// socket (ipc://...), the shape tetnic's IpcTetnicEngine speaks
// (see docs/ipc-door-contract). Clients are DEALERs; every frame
// carries the connection identity first and the msgpack payload second.
#pragma once
#include "msgpack.h"
#include <string>
#include <vector>

namespace doryd {

class Door {
public:
    // ipc:// (its socket file is for this user only) or tcp:// on loopback; the door asks nobody who they are.
    bool bind(const char * endpoint, std::string * error);
    // Waits up to wait_ms for one request. `identity` is what `reply` needs to
    // answer it; a frame that is no msgpack map comes back as NIL. False when
    // nothing came.
    bool receive(int wait_ms, std::vector<std::string> * identity, MpValue * request);
    // Sends a frame to a client; false if that client is gone.
    bool reply(const std::vector<std::string> & identity, const MpValue & frame);
    void shutdown();
    const char * endpoint() const { return endpoint_.c_str(); }

private:
    void * ctx_ = nullptr;
    void * sock_ = nullptr;
    std::string endpoint_;
};

} // namespace doryd
