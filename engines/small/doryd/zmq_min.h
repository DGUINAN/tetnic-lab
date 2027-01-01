// Minimal declarations of the libzmq C API used by doryd. The system
// ships libzmq.so.5 without the header on this box; the functions
// below are all part of the stable 4.3 ABI. Link against
// libzmq.so.5 by path (CMakeLists).
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *zmq_socket_t;
// zmq_msg_t of the 4.x ABI: 64 opaque bytes, aligned like a pointer.
struct zmq_msg_t { void * align[64 / sizeof(void *)]; };
typedef void *zmq_ctx_t;

// Values verified against this system's pyzmq wheel (libzmq 5.2.5,
// 2026-12-30): an earlier guess had ROUTER=DEALER and RCVTIMEO=20
// (EINVAL), which left the socket blocking and the scheduler starved.
#define ZMQ_REQ 3
#define ZMQ_REP 4
#define ZMQ_DEALER 5
#define ZMQ_ROUTER 6

#define ZMQ_RCVMORE 13
#define ZMQ_SNDMORE 2
#define ZMQ_RCVTIMEO 27
#define ZMQ_SNDTIMEO 28
#define ZMQ_LINGER 17
#define ZMQ_SNDHWM 23
#define ZMQ_ROUTER_MANDATORY 33
#define ZMQ_IPV6 42
#define ZMQ_POLLIN 1

zmq_ctx_t zmq_init(int io_threads);
zmq_socket_t zmq_socket(zmq_ctx_t context, int type);
int zmq_close(zmq_socket_t socket);
int zmq_ctx_term(zmq_ctx_t context);
int zmq_connect(zmq_socket_t socket, const char *endpoint);
int zmq_bind(zmq_socket_t socket, const char *endpoint);
int zmq_setsockopt(zmq_socket_t socket, int option, const void *optval, size_t optvallen);
int zmq_getsockopt(zmq_socket_t socket, int option, void *optval, size_t *optvallen);
int zmq_msg_init(zmq_msg_t *msg);
int zmq_msg_init_data(zmq_msg_t *msg, void *data, size_t size, void (*free_fn)(void *));
int zmq_msg_init_size(zmq_msg_t *msg, size_t size);
int zmq_msg_send(zmq_msg_t *msg, zmq_socket_t socket, int flags);
int zmq_msg_recv(zmq_msg_t *msg, zmq_socket_t socket, int flags);
void *zmq_msg_data(zmq_msg_t *msg);
size_t zmq_msg_size(zmq_msg_t *msg);
int zmq_msg_close(zmq_msg_t *msg);
const char *zmq_strerror(int errnum);
int zmq_errno(void);

#ifdef __cplusplus
}
#endif
