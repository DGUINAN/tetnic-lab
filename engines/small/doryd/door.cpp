#include "door.h"
#include "zmq_min.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace doryd {
namespace {

// 127.0.0.0/8 or ::1, written as a number; a name could mean anything.
bool is_loopback(const std::string & host) {
    in_addr a;
    in6_addr a6;
    if (inet_pton(AF_INET, host.c_str(), &a) == 1) return ntohl(a.s_addr) >> 24 == 127;
    return inet_pton(AF_INET6, host.c_str(), &a6) == 1 && IN6_IS_ADDR_LOOPBACK(&a6);
}

bool somebody_listens(const char * path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::strncpy(a.sun_path, path, sizeof a.sun_path - 1);
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    const bool yes = fd >= 0 && connect(fd, (const sockaddr *) &a, sizeof a) == 0;
    if (fd >= 0) close(fd);
    return yes;
}

} // namespace

bool Door::bind(const char * endpoint, std::string * error) {
    endpoint_ = endpoint;
    if (std::strncmp(endpoint, "ipc://", 6) != 0 && std::strncmp(endpoint, "tcp://", 6) != 0) {
        *error = std::string("unsupported endpoint scheme: ") + endpoint + " (use ipc:// or tcp://)";
        return false;
    }
    if (std::strncmp(endpoint, "tcp://", 6) == 0) {
        // host:port (allow [ipv6]:port)
        std::string rest = endpoint + 6;
        std::string host;
        size_t bracket = rest.find(']');
        if (!rest.empty() && rest[0] == '[') {
            if (bracket == std::string::npos || bracket + 1 >= rest.size() || rest[bracket + 1] != ':') {
                *error = "malformed tcp endpoint (want tcp://[host]:port)"; return false;
            }
            host = rest.substr(1, bracket - 1);
        } else {
            size_t colon = rest.rfind(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= rest.size()) {
                *error = "malformed tcp endpoint (want tcp://host:port)"; return false;
            }
            host = rest.substr(0, colon);
        }
        if (!is_loopback(host)) {
            *error = "a tcp door has no lock, so it opens only on this machine's loopback (127.0.0.1 or [::1]), not on " + host;
            return false;
        }
    }
    ctx_ = zmq_init(1);
    sock_ = ctx_ ? zmq_socket(ctx_, ZMQ_ROUTER) : nullptr;
    if (!sock_) { *error = std::string("zmq_socket failed: ") + zmq_strerror(zmq_errno()); return false; }
    const auto set = [&](int option, int value) { return zmq_setsockopt(sock_, option, &value, sizeof value) == 0; };
    // A frame for a client that is gone fails instead of vanishing, and a
    // client that reads slowly never holds up the others.
    if (!set(ZMQ_LINGER, 500) || !set(ZMQ_ROUTER_MANDATORY, 1) || !set(ZMQ_SNDHWM, 0) || !set(ZMQ_IPV6, std::strncmp(endpoint, "tcp://[", 7) == 0)) {
        *error = std::string("zmq_setsockopt failed: ") + zmq_strerror(zmq_errno());
        return false;
    }
    // libzmq would quietly take an ipc door away from a running doryd.
    if (std::strncmp(endpoint, "ipc://", 6) == 0 && somebody_listens(endpoint + 6)) {
        *error = std::string("another process already serves ") + endpoint;
        return false;
    }
    // The socket file of an ipc door is for this user only.
    const mode_t before = umask(0077);
    const int rc = zmq_bind(sock_, endpoint);
    umask(before);
    if (rc != 0) { *error = std::string("zmq_bind ") + endpoint + " failed: " + zmq_strerror(zmq_errno()); return false; }
    return true;
}

bool Door::receive(int wait_ms, std::vector<std::string> * identity, MpValue * request) {
    identity->clear();
    *request = MpValue();
    zmq_setsockopt(sock_, ZMQ_RCVTIMEO, &wait_ms, sizeof wait_ms);
    while (true) {  // the parts of one message arrive together
        zmq_msg_t msg;
        zmq_msg_init(&msg);
        if (zmq_msg_recv(&msg, sock_, 0) < 0) { zmq_msg_close(&msg); return false; }
        std::string part((const char *) zmq_msg_data(&msg), zmq_msg_size(&msg));
        zmq_msg_close(&msg);
        int more = 0;
        size_t len = sizeof more;
        zmq_getsockopt(sock_, ZMQ_RCVMORE, &more, &len);
        if (more) { identity->push_back(std::move(part)); continue; }
        if (std::getenv("DORYD_DEBUG")) std::fprintf(stderr, "[door] %zu bytes from a client with %zu identity frames\n", part.size(), identity->size());
        if (!mp_decode((const uint8_t *) part.data(), part.size(), request) || request->kind != MpValue::MAP) *request = MpValue();
        return true;
    }
}

bool Door::reply(const std::vector<std::string> & identity, const MpValue & frame) {
    const auto send = [&](const std::string & data, int flags) {
        zmq_msg_t msg;
        if (zmq_msg_init_size(&msg, data.size()) != 0) return false;
        std::memcpy(zmq_msg_data(&msg), data.data(), data.size());
        if (zmq_msg_send(&msg, sock_, flags) >= 0) return true;
        zmq_msg_close(&msg);
        return false;
    };
    for (const std::string & part : identity) if (!send(part, ZMQ_SNDMORE)) return false;
    return send(mp_encode(frame), 0);
}

void Door::shutdown() {
    if (sock_) zmq_close(sock_);
    if (ctx_) zmq_ctx_term(ctx_);
    sock_ = ctx_ = nullptr;
}

} // namespace doryd
