// SPDX-FileCopyrightText: 2023 David Andrs <andrsd@gmail.com>
// SPDX-License-Identifier: MIT

#pragma once

#include "mpi.h"
#include <vector>
#include <map>
#include <utility>
#include <cassert>
#include <concepts>
#include <optional>
#include <stdexcept>
#include "Datatype.h"
#include "Status.h"
#include "Request.h"
#include "Message.h"
#include "Operation.h"
#include "Error.h"
#include "Group.h"
#include "Tag.h"
#include "Info.h"

namespace mpicpp_lite {

class CartesianCommunicator;

/// Wrapper around `MPI_Comm`
class Communicator {
public:
    class Key {
    public:
        constexpr Key() : value_(0) {}
        explicit constexpr Key(int tag) : value_(tag) {}

        constexpr int
        value() const
        {
            return this->value_;
        }

        constexpr bool
        operator==(Key other) const
        {
            return this->value_ == other.value_;
        }

        constexpr bool
        operator==(int other) const
        {
            return this->value_ == other;
        }

        constexpr bool
        operator!=(Key other) const
        {
            return this->value_ != other.value_;
        }

        constexpr bool
        operator!=(int other) const
        {
            return this->value_ != other;
        }

    private:
        int value_;
    };

    /// Create `MPI_COMM_WORLD` communicator
    Communicator();

    /// Create communicator from an `MPI_Comm` one
    Communicator(const MPI_Comm & comm);

    /// Copy constructor
    Communicator(const Communicator & comm);

    /// Marks the communicator object for deallocation
    void free();

    /// Determine the rank of the executing process in a communicator
    ///
    /// @return Rank of the executing process
    int rank() const;

    /// Determine the number of processes in a communicator
    ///
    /// @return Number of processes
    int size() const;

    ///
    Communicator create(const Group & group, Tag tag = {}) const;

    /// Makes a new communicator to which topology information has been attached
    ///
    /// @param dims Number of processes in each dimension
    /// @param reorder Allow the function to reorder the processes
    CartesianCommunicator create_cartesian(const std::vector<int> & dims,
                                           bool reorder = false) const;

    /// Duplicates an existing communicator with all its cached information
    ///
    /// @return A new communicator over the same group as comm but with a new context.
    Communicator duplicate() const;

    /// Duplicates an existing communicator with all its cached information and associated info
    /// hints
    ///
    /// @param info Info object containing the hints to associate with the new communicator
    /// @return A new communicator over the same group as comm but with a new context.
    Communicator duplicate(const Info & info) const;

    /// Non-blocking duplication of an existing communicator
    ///
    /// @return Pair with the new communicator and the request associated with the duplication
    std::pair<Communicator, Request> iduplicate() const;

    /// Non-blocking duplication of an existing communicator with info hints
    ///
    /// @param info Info object containing the hints to associate with the new communicator
    /// @return Pair with the new communicator and the request associated with the duplication
    std::pair<Communicator, Request> iduplicate(const Info & info) const;

    /// Accesses the group associated with given communicator
    ///
    /// @return Group corresponding to communicator
    Group group() const;

    ///
    bool is_valid() const;

    /// Send data to another process
    ///
    /// @tparam T C++ type of the data
    /// @param dest Destination rank
    /// @param tag Message tag
    /// @param value Value to send
    template <typename T>
    void send(int dest, Tag tag, const T & value) const;

    /// Send data to another process
    ///
    /// @tparam T C++ type of the data
    /// @param dest Destination rank
    /// @param tag Message tag
    /// @param values Values to send
    /// @param n Number of values to send
    template <typename T>
    void send(int dest, Tag tag, const T * values, int n) const;

    /// Send `std::vector` of data to another process
    ///
    /// @tparam T C++ type of the data
    /// @param dest Destination rank
    /// @param tag Message tag
    /// @param value Vector of `T` to send
    template <typename T, typename A>
    void send(int dest, Tag tag, const std::vector<T, A> & value) const;

    /// Send a message to another process without any data
    ///
    /// @param dest Destination rank
    /// @param tag Message tag
    void send(int dest, Tag tag) const;

    /// Receive data from a remote process
    ///
    /// @tparam T C++ type of the data
    /// @param source Source rank
    /// @param tag Message tag
    /// @param value Variable to recieve the data
    /// @return `Status` of the operation
    template <typename T>
    Status recv(int source, Tag tag, T & value) const;

    /// Receive data from a remote process
    ///
    /// @tparam T C++ type of the data
    /// @param source Source rank
    /// @param tag Message tag
    /// @param values Variable to recieve the data
    /// @param n Number of values to receive
    /// @return `Status` of the operation
    template <typename T>
    Status recv(int source, Tag tag, T * values, int n) const;

    /// Receive std::vector of data from a remote process
    ///
    /// @tparam T C++ type of the data
    /// @param source Source rank
    /// @param tag Message tag
    /// @param value Variable to recieve the data
    /// @return `Status` of the operation
    template <typename T, typename A>
    Status recv(int source, Tag tag, std::vector<T, A> & value) const;

    /// Receive a message from a remote process without any data
    ///
    /// @param source Source rank
    /// @param tag Message tag
    /// @return `Status` of the operation
    Status recv(int source, Tag tag) const;

    /// Blocks until a message is available
    ///
    /// @param source Rank of source or `ANY_SOURCE`
    /// @param tag Message tag or `ANY_TAG`
    /// @return Status object
    Status probe(int source, Tag tag) const;

    /// Send a message to a remote process without blocking
    ///
    /// @tparam T C++ type of the data
    /// @param dest Destination rank
    /// @param tag Message tag
    /// @param value Value to send
    /// @return Communication `Request`
    template <typename T>
    Request isend(int dest, Tag tag, const T & value) const;

    /// Send a std::vector of values to a remote process without blocking
    ///
    /// @tparam T C++ type of the data
    /// @param dest Destination rank
    /// @param tag Message tag
    /// @param value Values to send
    /// @return Communication `Request`
    template <typename T, typename A>
    Request isend(int dest, Tag tag, const std::vector<T, A> & values) const;

    /// Send a message to a remote process without blocking
    ///
    /// @tparam T C++ type of the data
    /// @param dest Destination rank
    /// @param tag Message tag
    /// @param values Values to send
    /// @param n Number of values to send
    /// @return Communication `Request`
    template <typename T>
    Request isend(int dest, Tag tag, const T * values, int n) const;

    /// Receive a message from a remote process without blocking
    ///
    /// @tparam T C++ type of the data
    /// @param source Source rank
    /// @param tag Message tag
    /// @param value Variable to recieve the data
    /// @return Communication `Request`
    template <typename T>
    Request irecv(int source, Tag tag, T & value) const;

    /// Receive a message from a remote process without blocking
    ///
    /// @tparam T C++ type of the data
    /// @param source Source rank
    /// @param tag Message tag
    /// @param values Variable to recieve the data
    /// @param n Number of values to receive
    template <typename T>
    Request irecv(int source, Tag tag, T * values, int n) const;

    /// Send and receive messages in a single blocking call
    template <typename TSend, typename TRecv>
    Status send_recv(int dest,
                     Tag send_tag,
                     const TSend & send_value,
                     int source,
                     Tag recv_tag,
                     TRecv & recv_value) const;

    /// Send and receive messages in a single blocking call
    template <typename TSend, typename TRecv>
    Status send_recv(int dest,
                     Tag send_tag,
                     const TSend * send_values,
                     int send_count,
                     int source,
                     Tag recv_tag,
                     TRecv * recv_values,
                     int recv_count) const;

    /// Send and receive messages in a single non-blocking call
    template <typename TSend, typename TRecv>
    Request isend_recv(int dest,
                       Tag send_tag,
                       const TSend & send_value,
                       int source,
                       Tag recv_tag,
                       TRecv & recv_value) const;

    /// Send and receive messages in a single non-blocking call
    template <typename TSend, typename TRecv>
    Request isend_recv(int dest,
                       Tag send_tag,
                       const TSend * send_values,
                       int send_count,
                       int source,
                       Tag recv_tag,
                       TRecv * recv_values,
                       int recv_count) const;

    /// Nonblocking test for a message
    ///
    /// @param source Rank of source or `ANY_SOURCE`
    /// @param tag Message tag or `ANY_TAG`
    /// @return `true` if a message with the specified source, and tag is available, `false`
    ///          otherwise
    std::optional<Status> iprobe(int source, Tag tag) const;

    /// Nonblocking test for a message
    ///
    /// @param source Rank of source or `ANY_SOURCE`
    /// @param tag Message tag or `ANY_TAG`
    /// @param status Status object
    /// @return `true` if a message with the specified source, and tag is available, `false`
    ///          otherwise
    bool iprobe(int source, Tag tag, Status & status) const;

    /// Blocking receive of message matched by `mprobe` or `improbe`.
    ///
    /// @param values Values to receive
    /// @param n Number of values to receive
    /// @param message Message
    /// @return Status object
    template <typename T>
    Status mrecv(T * values, int n, Message & message);

    template <typename T, typename A>
    Status mrecv(std::vector<T, A> & values, Message & message, Status status);

    Status mrecv(Message & message);

    /// Blocking matched probe for a message
    ///
    /// @param source Rank of source or `ANY_SOURCE`
    /// @param tag Message tag or `ANY_TAG`
    /// @return Message and Status (needed by a subsequent call to `mrecv`)
    std::tuple<Message, Status> mprobe(int source, Tag tag) const;

    /// Nonblocking receive of message matched by `mprobe` or `improbe`.
    ///
    /// @param values Values to receive
    /// @param n Number of values to receive
    /// @param message Message
    /// @return Communication request
    template <typename T>
    Request imrecv(T * values, int n, Message & message);

    template <typename T, typename A>
    Request imrecv(std::vector<T, A> & values, Message & message, Status status);

    Request imrecv(Message & message);

    /// Nonblocking matched probe for a message
    ///
    /// @param source Rank of source or `ANY_SOURCE`
    /// @param tag Message tag or `ANY_TAG`
    /// @return Matched message, or an empty object if no message is available
    std::optional<std::tuple<Message, Status>> improbe(int source, Tag tag) const;

    /// Wait for all processes within a communicator to reach the barrier.
    void barrier() const;

    /// Wait for all processes within a communicator to reach the barrier (non-blocking).
    Request ibarrier() const;

    /// Broadcast a value from a root process to all other processes
    ///
    /// @tparam T C++ type of the data
    /// @param value Value to send
    /// @param root Rank of the sending process
    template <typename T>
    void broadcast(T & value, int root) const;

    /// Broadcast a std::vector of values from a root process to all other processes
    ///
    /// @tparam T C++ type of the data
    /// @param value Value to send
    /// @param root Rank of the sending process
    template <typename T>
    void broadcast(std::vector<T> & value, int root) const;

    /// Broadcast a value from a root process to all other processes
    ///
    /// @tparam T C++ type of the data
    /// @param values Values to send
    /// @param n Number of values to send
    /// @param root Rank of the sending process
    template <typename T>
    void broadcast(T * values, int n, int root) const;

    /// Broadcast a map from a root process to all other processes
    ///
    /// @tparam KEY Key in the map
    /// @tparam VALUE Value in the map
    /// @param map map to send
    /// @param root Rank of the sending process
    template <typename KEY, typename VALUE>
    void broadcast(std::map<KEY, VALUE> & map, int root) const;

    /// Broadcast a value from a root process to all other processes (non-blocking)
    template <typename T>
    Request ibroadcast(T & value, int root) const;

    /// Broadcast a std::vector of values from a root process to all other processes (non-blocking)
    template <typename T>
    Request ibroadcast(std::vector<T> & value, int root) const;

    /// Broadcast a value from a root process to all other processes (non-blocking)
    template <typename T>
    Request ibroadcast(T * values, int n, int root) const;

    /// Gather together values from a group of processes
    ///
    /// @tparam T C++ type of the data
    /// @param in_value Value to send
    /// @param out_values Receiving variable
    /// @param root Rank of receiving process
    template <typename T>
    void gather(const T & in_value, T * out_values, int root) const;

    /// Gather together values from a group of processes
    ///
    /// @tparam T C++ type of the data
    /// @param in_value Value to send
    /// @param out_values Receiving variable
    /// @param root Rank of receiving process
    template <typename T>
    void gather(const T & in_value, std::vector<T> & out_values, int root) const;

    /// Gather together values from a group of processes
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param n Number of values to send
    /// @param out_values Receiving variable
    /// @param root Rank of receiving process
    template <typename T>
    void gather(const T * in_values, int n, T * out_values, int root) const;

    /// Gather together values from a group of processes
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param n Number of values to send
    /// @param out_values Receiving variable
    /// @param root Rank of receiving process
    template <typename T>
    void gather(const T * in_values, int n, std::vector<T> & out_values, int root) const;

    /// Gather together values from a group of processes
    ///
    /// @tparam T C++ datatype
    /// @param in_values[in] Values to send
    /// @param out_values[out] Buffer to receive the data
    /// @param out_counts[in] Integer array (of length group size) containing the number of elements
    ///        that are to be received from each process
    /// @param out_offsets[in] Integer array (of length group size). Entry `i` specifies the
    ///        displacement (relative to out_values) at which to place the incoming data from
    ///        process `i`
    /// @param root Rank of receiving process
    template <typename T>
    void gather(const std::vector<T> & in_values,
                std::vector<T> & out_values,
                const std::vector<int> & out_counts,
                const std::vector<int> & out_offsets,
                int root) const;

    /// Gather together values from a group of processes (non-blocking)
    template <typename T>
    Request igather(const T & in_value, T * out_values, int root) const;

    /// Gather together values from a group of processes (non-blocking)
    template <typename T>
    Request igather(const T & in_value, std::vector<T> & out_values, int root) const;

    /// Gather together values from a group of processes (non-blocking)
    template <typename T>
    Request igather(const T * in_values, int n, T * out_values, int root) const;

    /// Gather together values from a group of processes (non-blocking)
    template <typename T>
    Request igather(const T * in_values, int n, std::vector<T> & out_values, int root) const;

    /// Gather together values from a group of processes (non-blocking)
    template <typename T>
    Request igather(const std::vector<T> & in_values,
                    std::vector<T> & out_values,
                    const std::vector<int> & counts,
                    const std::vector<int> & offsets,
                    int root) const;

    /// Gathers data from all tasks and distribute the combined data to all tasks
    ///
    /// @tparam T C++ type of the data
    /// @param in_value Value to send
    /// @param n Number of values to send
    /// @param out_values Receiving variable
    /// @param m Number of values to receive
    template <typename T>
    void all_gather(const T * in_value, int n, T * out_values, int m) const;

    /// Gathers data from all tasks and distribute the combined data to all tasks
    ///
    /// @tparam T C++ type of the data
    /// @param in_value Value to send
    /// @param out_values Receiving variable
    template <typename T>
    void all_gather(const T & in_value, std::vector<T> & out_values) const;

    /// Gathers data from all tasks and distribute the combined data to all tasks
    ///
    /// @tparam T C++ type of the data
    /// @param in_value Vector of values to send (the size of this vector can be different on every
    ///                 process)
    /// @param out_values Receiving variable
    template <typename T>
    void all_gather(const std::vector<T> & in_value, std::vector<T> & out_values) const;

    /// Gathers data from all tasks and deliver the combined data to all tasks
    ///
    /// @tparam T C++ datatype
    /// @param in_values[in] Values to send
    /// @param out_values[out] Buffer to receive the data
    /// @param out_counts[in] Integer array (of length group size) containing the number of elements
    ///        that are to be received from each process
    /// @param out_offsets[in] Integer array (of length group size). Entry `i` specifies the
    ///        displacement (relative to out_values) at which to place the incoming data from
    ///        process `i`
    template <typename T>
    void all_gather(const std::vector<T> & in_values,
                    std::vector<T> & out_values,
                    const std::vector<int> & out_counts,
                    const std::vector<int> & out_offsets) const;

    /// Gathers data from all tasks and distribute the combined data to all tasks (non-blocking)
    template <typename T>
    Request iall_gather(const T * in_value, int n, T * out_values, int m) const;

    /// Gathers data from all tasks and distribute the combined data to all tasks (non-blocking)
    template <typename T>
    Request iall_gather(const T & in_value, std::vector<T> & out_values) const;

    /// Gathers data from all tasks and deliver the combined data to all tasks (non-blocking)
    template <typename T>
    Request iall_gather(const std::vector<T> & in_values,
                        std::vector<T> & out_values,
                        const std::vector<int> & out_counts,
                        const std::vector<int> & out_offsets) const;

    /// Send data from one process to all other processes in a communicator
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param out_value Receiving variable
    /// @param root Rank of the sending process
    template <typename T>
    void scatter(const T * in_values, T & out_value, int root) const;

    /// Send data from one process to all other processes in a communicator
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param out_value Receiving variable
    /// @param root Rank of the sending process
    template <typename T>
    void scatter(const std::vector<T> & in_values, T & out_value, int root) const;

    /// Send data from one process to all other processes in a communicator
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param out_values Receiving variable
    /// @param n Number of values to send
    /// @param root Rank of the sending process
    template <typename T>
    void scatter(const T * in_values, T * out_values, int n, int root) const;

    /// Send data from one process to all other processes in a communicator
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param out_values Receiving variable
    /// @param n Number of values to send
    /// @param root Rank of the sending process
    template <typename T>
    void scatter(const std::vector<T> & in_values, T * out_values, int n, int root) const;

    /// Send data from one process to all other processes in a communicator (non-blocking)
    template <typename T>
    Request iscatter(const T * in_values, T & out_value, int root) const;

    /// Send data from one process to all other processes in a communicator (non-blocking)
    template <typename T>
    Request iscatter(const std::vector<T> & in_values, T & out_value, int root) const;

    /// Send data from one process to all other processes in a communicator (non-blocking)
    template <typename T>
    Request iscatter(const T * in_values, T * out_values, int n, int root) const;

    /// Send data from one process to all other processes in a communicator (non-blocking)
    template <typename T>
    Request iscatter(const std::vector<T> & in_values, T * out_values, int n, int root) const;

    /// Send data from one process to all other processes in a communicator (non-blocking)
    template <typename T>
    Request iscatter(const std::vector<T> & in_values,
                     const std::vector<int> & counts,
                     const std::vector<int> & offsets,
                     std::vector<T> & out_values,
                     int root) const;

    /// Reduce values on all processes to a single value
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_values Values to send
    /// @param n Number of values to send
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    /// @param root Rank of root process
    template <typename T, typename Op>
    void reduce(const T * in_values, int n, T * out_values, Op op, int root) const;

    /// Reduce values on all processes to a single value
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_values Values to send
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    /// @param root Rank of root process
    template <typename T, typename Op>
    void
    reduce(std::vector<T> const & in_values, std::vector<T> & out_values, Op op, int root) const;

    /// Reduce values on all processes to a single value
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_value Values to send
    /// @param out_value Receiving variable
    /// @param op Reduce operation
    /// @param root Rank of root process
    template <typename T, typename Op>
    void reduce(const T & in_value, T & out_value, Op op, int root) const;

    /// Reduce values on all processes to a single value (in place)
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param n Number of values
    /// @param value/values Value(s) to reduce
    /// @param op Reduce operation
    /// @param root Rank of root process
    template <typename T, typename Op>
    void reduce(int n, T * values, Op op, int root) const;
    template <typename T, typename Op>
    void reduce(std::vector<T> & values, Op op, int root) const;
    template <typename T, typename Op>
    void reduce(T & value, Op op, int root) const;

    /// Reduce values on all processes to a single value (non-blocking)
    template <typename T, typename Op>
    Request ireduce(const T * in_values, int n, T * out_values, Op op, int root) const;

    /// Reduce values on all processes to a single value (non-blocking)
    template <typename T, typename Op>
    Request
    ireduce(const std::vector<T> & in_values, std::vector<T> & out_values, Op op, int root) const;

    /// Reduce values on all processes to a single value (non-blocking)
    template <typename T, typename Op>
    Request ireduce(const T & in_value, T & out_value, Op op, int root) const;

    /// Combine values from all processes and distributes the result back to all processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_values Values to send
    /// @param n Number of values to send
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void all_reduce(const T * in_values, int n, T * out_values, Op op) const;

    /// Combine values from all processes and distributes the result back to all processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_values Values to send
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void all_reduce(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const;

    /// Combine values from all processes and distributes the result back to all processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_value Values to send
    /// @param out_value Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void all_reduce(const T & in_value, T & out_value, Op op) const;

    /// Combine values from all processes and distributes the result back to all processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param value Send/receive variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void all_reduce(T & value, Op op) const;

    /// Combine values from all processes and distributes the result back to all processes (in
    /// place)
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param values Values to reduce
    /// @param op Reduce operation
    template <typename T, typename Op>
    void all_reduce(int n, T * values, Op op) const;
    template <typename T, typename Op>
    void all_reduce(std::vector<T> & out_values, Op op) const;

    /// Combines values from all processes and distributes the result back to all processes in a
    /// nonblocking way
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_values Values to send
    /// @param n Number of values to send
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    Request iall_reduce(const T * in_values, int n, T * out_values, Op) const;

    /// Combines values from all processes and distributes the result back to all processes in a
    /// nonblocking way
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_values Values to send
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    Request iall_reduce(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const;

    /// Combines values from all processes and distributes the result back to all processes in a
    /// nonblocking way
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduce operation
    /// @param in_values Values to send
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    Request iall_reduce(const T & in_value, T & out_value, Op op) const;

    /// Sends data from all to all processes
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param n Number valus to send
    /// @param out_values Receiving variable
    /// @param m Values to receive
    template <typename T>
    void all_to_all(const T * in_values, int n, T * out_values, int m) const;

    /// Sends data from all to all processes
    ///
    /// @tparam T C++ type of the data
    /// @param in_values Values to send
    /// @param out_values Receiving variable
    template <typename T>
    void all_to_all(const std::vector<T> & in_values, std::vector<T> & out_values) const;

    /// Sends data from all to all processes
    template <typename T>
    void all_to_all(const std::vector<std::vector<T>> & in_values,
                    std::vector<T> & out_values) const;

    /// Sends data from all to all processes; each process may send a different amount of data and
    /// provide displacements for the input and output data.
    ///
    /// @tparam T C++ datatype
    /// @param in_values[in] Values to send
    /// @param in_counts[in] Integer array equal to the group size specifying the number of elements
    ///        to send to each processor
    /// @param in_offsets[in] integer array (of length group size). Entry `j` specifies the
    ///        displacement relative to sendbuf from which to take the outgoing data destined for
    ///        process `j`
    /// @param out_values[out] Buffer that will receive the data
    /// @param out_counts[in] Integer array equal to the group size specifying the maximum number of
    ///        elements that can be received from each processor
    /// @param out_offsets[in] Integer array (of length group size). Entry `i` specifies the
    ///        displacement relative to recvbuf at which to place the incoming data from process `i`
    template <typename T>
    void all_to_all(const std::vector<T> & in_values,
                    const std::vector<int> & in_counts,
                    const std::vector<int> & in_offsets,
                    std::vector<T> & out_values,
                    const std::vector<int> & out_counts,
                    const std::vector<int> & out_offsets) const;

    /// Sends data from all to all processes (non-blocking)
    template <typename T>
    Request iall_to_all(const T * in_values, int n, T * out_values, int m) const;

    /// Sends data from all to all processes (non-blocking)
    template <typename T>
    Request iall_to_all(const std::vector<T> & in_values, std::vector<T> & out_values) const;

    /// Sends data from all to all processes (non-blocking)
    template <typename T>
    Request iall_to_all(const std::vector<T> & in_values,
                        const std::vector<int> & in_counts,
                        const std::vector<int> & in_offsets,
                        std::vector<T> & out_values,
                        const std::vector<int> & out_counts,
                        const std::vector<int> & out_offsets) const;

    /// Split a communicator
    ///
    /// @param color Control of subset assignment. Processes with the same color are in the same
    ///              new communicator
    /// @param key Control of rank assignment. This is the rank of the calling process in the new
    ///            communicator
    Communicator split(int color, int key) const;

    /// Creates new communicators based on split types and keys
    ///
    /// @param split_type Type of processes to be grouped together
    /// @param key Control of rank assignment
    Communicator split_type(CommType split_type, int key, Info = {}) const;

    /// Computes the scan (partial reductions) of data on a collection of processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduction operation
    /// @param in_values Values to perform the scan on
    /// @param n Number of values to scan (size of `in_values`)
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void scan(const T * in_values, int n, T * out_values, Op op) const;

    /// Computes the scan (partial reductions) of data on a collection of processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduction operation
    /// @param in_values Values to perform the scan on
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void scan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const;

    /// Computes the scan (partial reductions) of data on a collection of processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduction operation
    /// @param in_value Value to perform the scan on
    /// @param out_value Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void scan(const T & in_value, T & out_value, Op op) const;

    /// Computes the scan (partial reductions) of data on a collection of processes (non-blocking)
    template <typename T, typename Op>
    Request iscan(const T * in_values, int n, T * out_values, Op op) const;

    /// Computes the scan (partial reductions) of data on a collection of processes (non-blocking)
    template <typename T, typename Op>
    Request iscan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const;

    /// Computes the scan (partial reductions) of data on a collection of processes (non-blocking)
    template <typename T, typename Op>
    Request iscan(const T & in_value, T & out_value, Op op) const;

    /// Computes the exclusive scan (partial reductions) of data on a collection of processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduction operation
    /// @param in_values Values to perform the scan on
    /// @param n Number of values to scan (size of `in_values`)
    /// @param out_value Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void exscan(const T * in_values, int n, T * out_value, Op op) const;

    /// Computes the exclusive scan (partial reductions) of data on a collection of processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduction operation
    /// @param in_values Values to perform the scan on
    /// @param out_values Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void exscan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const;

    /// Computes the exclusive scan (partial reductions) of data on a collection of processes
    ///
    /// @tparam T C++ type of the data
    /// @tparam Op Type of the reduction operation
    /// @param in_value Value to perform the scan on
    /// @param out_value Receiving variable
    /// @param op Reduce operation
    template <typename T, typename Op>
    void exscan(const T & in_value, T & out_value, Op op) const;

    /// Computes the exclusive scan (partial reductions) of data on a collection of processes
    /// (non-blocking)
    template <typename T, typename Op>
    Request iexscan(const T * in_values, int n, T * out_value, Op op) const;

    /// Computes the exclusive scan (partial reductions) of data on a collection of processes
    /// (non-blocking)
    template <typename T, typename Op>
    Request iexscan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const;

    /// Computes the exclusive scan (partial reductions) of data on a collection of processes
    /// (non-blocking)
    template <typename T, typename Op>
    Request iexscan(const T & in_value, T & out_value, Op op) const;

    /// Retrieves attribute value by key
    ///
    /// @param key Key of the attribute to get
    /// @return Attribute value, if found, otherwise `std::nullopt`
    template <typename T>
        requires std::copyable<T>
    std::optional<T> attr(Key key) const;

    /// Stores attribute value associated with a key
    template <typename T>
        requires std::copyable<T>
    void set_attr(Key key, const T & val);

    /// Deletes an attribute value associated with a key on a communicator
    ///
    /// @param key Key of the attribute to delete
    void delete_attr(Key key);

    /// Set new configuration hints for a communicator
    ///
    /// @param info Info object containing the new hints
    void set_info(const Info & info) const;

    /// Get active hints associated with a communicator
    ///
    /// @return Info object containing the hints
    Info info() const;

    /// Set the print name for an MPI communicator
    ///
    /// @param name The character string which is remembered as the name
    void set_name(const char * name) const;

    /// Get the print name associated with the MPI communicator
    ///
    /// @return The name of the communicator
    std::string name() const;

    enum ComparisonResult {
        IDENTICAL = MPI_IDENT,
        CONGRUENT = MPI_CONGRUENT,
        SIMILAR = MPI_SIMILAR,
        UNEQUAL = MPI_UNEQUAL,
    };

    /// Abort all tasks in the group of this communicator
    ///
    /// @param errcode Error code to return to invoking environment
    void abort(int errcode) const;

    /// Cast operator so we can pass this directly in MPI API
    operator MPI_Comm() const;

    /// Check if communicator
    operator bool() const;

    void set_error_handler();

protected:
    MPI_Comm comm_;

public:
    static inline Key
    create_key(void * extra_state = nullptr)
    {
        int keyval = MPI_KEYVAL_INVALID;
        MPI_CHECK(MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN,
                                         MPI_COMM_NULL_DELETE_FN,
                                         &keyval,
                                         extra_state));
        Environment::comm_key_vals_.push_back(keyval);
        return Key { keyval };
    }

    /// Compares two communicators
    ///
    /// @param c1 First communicator
    /// @param c2 Second communicator
    /// @return Comparison result
    static ComparisonResult compare(const Communicator & c1, const Communicator & c2);
};

//

/// Cartesian communicator
class CartesianCommunicator : public Communicator {
    template <bool...>
    struct bool_pack {};

    template <class... U>
    using conjunction = std::is_same<bool_pack<true, U::value...>, bool_pack<U::value..., true>>;

    template <typename... U>
    using all_integral = typename conjunction<std::is_integral<U>...>::type;

public:
    /// Retrieves Cartesian topology information associated with a communicator
    ///
    /// @return Number of dimensions of the Cartesian structure
    int dimensions() const;

    /// Determines process rank in communicator given Cartesian location
    ///
    /// @tparam ARGS Integral types
    /// @param args Cartesian coordinates
    /// @return Rank of the process
    template <typename... ARGS>
    int rank(ARGS... args) const;

    /// Determines process coords in cartesian topology given rank in group
    ///
    /// @param rank Rank of the process
    /// @return Cartesian coordinates
    std::vector<int> coords(int rank) const;

private:
    CartesianCommunicator(MPI_Comm comm);

    friend class Communicator;
};

//

constexpr Communicator::Key tag_ub { MPI_TAG_UB };
[[deprecated]] constexpr Communicator::Key host { MPI_HOST };
constexpr Communicator::Key io { MPI_IO };
constexpr Communicator::Key wtime_is_global { MPI_WTIME_IS_GLOBAL };
constexpr Communicator::Key keyval_invalid { MPI_KEYVAL_INVALID };

inline Communicator::Communicator() : comm_(MPI_COMM_WORLD) {}

inline Communicator::Communicator(const MPI_Comm & comm) : comm_(comm) {}

inline Communicator::Communicator(const Communicator & comm) : comm_(comm.comm_) {}

inline void
Communicator::free()
{
    MPI_CHECK_SELF(MPI_Comm_free(&this->comm_));
    this->comm_ = MPI_COMM_NULL;
}

inline int
Communicator::rank() const
{
    int r;
    MPI_Comm_rank(this->comm_, &r);
    return r;
}

inline int
Communicator::size() const
{
    int sz;
    MPI_Comm_size(this->comm_, &sz);
    return sz;
}

inline Communicator
Communicator::create(const Group & group, Tag tag) const
{
    Communicator new_comm;
    MPI_CHECK_SELF(MPI_Comm_create_group(this->comm_, group.group_, tag.value(), &new_comm.comm_));
    return new_comm;
}

inline CartesianCommunicator
Communicator::create_cartesian(const std::vector<int> & dims, bool reorder) const
{
    MPI_Comm new_comm;
    std::vector<int> periods(dims.size(), 0);
    MPI_CHECK_SELF(
        MPI_Cart_create(this->comm_, dims.size(), dims.data(), periods.data(), reorder, &new_comm));
    return CartesianCommunicator(new_comm);
}

inline Communicator
Communicator::duplicate() const
{
    MPI_Comm new_comm;
    MPI_CHECK_SELF(MPI_Comm_dup(this->comm_, &new_comm));
    return { new_comm };
}

inline Communicator
Communicator::duplicate(const Info & info) const
{
    MPI_Comm new_comm;
    MPI_CHECK_SELF(MPI_Comm_dup_with_info(this->comm_, info.native(), &new_comm));
    return { new_comm };
}

inline std::pair<Communicator, Request>
Communicator::iduplicate() const
{
    Communicator new_comm;
    Request request;
    MPI_CHECK_SELF(MPI_Comm_idup(this->comm_, &new_comm.comm_, &request.native()));
    return { new_comm, request };
}

inline std::pair<Communicator, Request>
Communicator::iduplicate([[maybe_unused]] const Info & info) const
{
#if (MPI_VERSION >= 4)
    Communicator new_comm;
    Request request;
    MPI_CHECK_SELF(
        MPI_Comm_idup_with_info(this->comm_, info.native(), &new_comm.comm_, &request.native()));
    return { new_comm, request };
#else
    throw std::runtime_error("Communicator::iduplicate(info) is available from MPI 4+");
#endif
}

inline Group
Communicator::group() const
{
    Group g;
    MPI_CHECK_SELF(MPI_Comm_group(this->comm_, &g.group_));
    return g;
}

inline bool
Communicator::is_valid() const
{
    return this->comm_ != MPI_COMM_NULL;
}

// Send

template <typename T>
inline void
Communicator::send(int dest, Tag tag, const T & value) const
{
    send(dest, tag, &value, 1);
}

template <typename T>
inline void
Communicator::send(int dest, Tag tag, const T * values, int n) const
{
    MPI_CHECK_SELF(
        MPI_Send(const_cast<T *>(values), n, mpi_datatype<T>(), dest, tag.value(), this->comm_));
}

template <typename T, typename A>
inline void
Communicator::send(int dest, Tag tag, const std::vector<T, A> & value) const
{
    typename std::vector<T, A>::size_type size = value.size();
    send(dest, tag, value.data(), size);
}

inline void
Communicator::send(int dest, Tag tag) const
{
    MPI_CHECK_SELF(MPI_Send(MPI_BOTTOM, 0, MPI_PACKED, dest, tag.value(), this->comm_));
}

template <>
inline void
Communicator::send(int dest, Tag tag, const std::string & value) const
{
    if (size() < 2)
        return;
    send(dest, tag, value.data(), value.size());
}

// Recv

template <typename T>
inline Status
Communicator::recv(int source, Tag tag, T & value) const
{
    return recv(source, tag, &value, 1);
}

template <typename T>
inline Status
Communicator::recv(int source, Tag tag, T * values, int n) const
{
    Status status;
    MPI_CHECK_SELF(MPI_Recv(const_cast<T *>(values),
                            n,
                            mpi_datatype<T>(),
                            source,
                            tag.value(),
                            this->comm_,
                            &status.native()));
    return status;
}

template <typename T, typename A>
inline Status
Communicator::recv(int source, Tag tag, std::vector<T, A> & values) const
{
    Status status;
    MPI_CHECK_SELF(MPI_Probe(source, tag.value(), this->comm_, &status.native()));
    auto size = status.count<T>();
    values.resize(size);
    return recv(source, tag, values.data(), size);
}

inline Status
Communicator::recv(int source, Tag tag) const
{
    Status status;
    MPI_CHECK_SELF(
        MPI_Recv(MPI_BOTTOM, 0, MPI_PACKED, source, tag.value(), this->comm_, &status.native()));
    return status;
}

template <>
inline Status
Communicator::recv(int source, Tag tag, std::string & value) const
{
    std::vector<char> str;
    auto status = recv(source, tag, str);
    value.assign(str.begin(), str.end());
    return status;
}

// Probe

inline Status
Communicator::probe(int source, Tag tag) const
{
    Status status;
    MPI_CHECK_SELF(MPI_Probe(source, tag.value(), this->comm_, &status.native()));
    return status;
}

// Isend

template <typename T>
inline Request
Communicator::isend(int dest, Tag tag, const T & value) const
{
    return isend(dest, tag, &value, 1);
}

template <typename T, typename A>
inline Request
Communicator::isend(int dest, Tag tag, const std::vector<T, A> & values) const
{
    return isend(dest, tag, values.data(), values.size());
}

template <typename T>
inline Request
Communicator::isend(int dest, Tag tag, const T * values, int n) const
{
    assert(values != nullptr);
    Request request;
    MPI_CHECK_SELF(MPI_Isend(const_cast<T *>(values),
                             n,
                             mpi_datatype<T>(),
                             dest,
                             tag.value(),
                             this->comm_,
                             &request.native()));
    return request;
}

// Irecv

template <typename T>
inline Request
Communicator::irecv(int source, Tag tag, T & value) const
{
    return irecv(source, tag, &value, 1);
}

template <typename T>
inline Request
Communicator::irecv(int source, Tag tag, T * values, int n) const
{
    assert(values != nullptr);
    Request request;
    MPI_CHECK_SELF(MPI_Irecv(const_cast<T *>(values),
                             n,
                             mpi_datatype<T>(),
                             source,
                             tag.value(),
                             this->comm_,
                             &request.native()));
    return request;
}

template <typename TSend, typename TRecv>
inline Status
Communicator::send_recv(int dest,
                        Tag send_tag,
                        const TSend & send_value,
                        int source,
                        Tag recv_tag,
                        TRecv & recv_value) const
{
    return send_recv(dest, send_tag, &send_value, 1, source, recv_tag, &recv_value, 1);
}

template <typename TSend, typename TRecv>
inline Status
Communicator::send_recv(int dest,
                        Tag send_tag,
                        const TSend * send_values,
                        int send_count,
                        int source,
                        Tag recv_tag,
                        TRecv * recv_values,
                        int recv_count) const
{
    Status status;
    MPI_CHECK_SELF(MPI_Sendrecv(const_cast<TSend *>(send_values),
                                send_count,
                                mpi_datatype<TSend>(),
                                dest,
                                send_tag.value(),
                                recv_values,
                                recv_count,
                                mpi_datatype<TRecv>(),
                                source,
                                recv_tag.value(),
                                this->comm_,
                                &status.native()));
    return status;
}

template <typename TSend, typename TRecv>
inline Request
Communicator::isend_recv(int dest,
                         Tag send_tag,
                         const TSend & send_value,
                         int source,
                         Tag recv_tag,
                         TRecv & recv_value) const
{
    return isend_recv(dest, send_tag, &send_value, 1, source, recv_tag, &recv_value, 1);
}

template <typename TSend, typename TRecv>
inline Request
Communicator::isend_recv([[maybe_unused]] int dest,
                         [[maybe_unused]] Tag send_tag,
                         [[maybe_unused]] const TSend * send_values,
                         [[maybe_unused]] int send_count,
                         [[maybe_unused]] int source,
                         [[maybe_unused]] Tag recv_tag,
                         [[maybe_unused]] TRecv * recv_values,
                         [[maybe_unused]] int recv_count) const
{
#if (MPI_VERSION >= 4)
    Request request;
    MPI_CHECK_SELF(MPI_Isendrecv(const_cast<TSend *>(send_values),
                                 send_count,
                                 mpi_datatype<TSend>(),
                                 dest,
                                 send_tag.value(),
                                 recv_values,
                                 recv_count,
                                 mpi_datatype<TRecv>(),
                                 source,
                                 recv_tag.value(),
                                 this->comm_,
                                 &request.native()));
    return request;
#else
    throw std::runtime_error("Communicator::isend_recv() is available from MPI 4+");
#endif
}

inline std::optional<Status>
Communicator::iprobe(int source, Tag tag) const
{
    Status status;
    int flag;
    MPI_CHECK_SELF(MPI_Iprobe(source, tag.value(), this->comm_, &flag, &status.native()));
    if (flag != 0)
        return status;
    else
        return std::nullopt;
}

inline bool
Communicator::iprobe(int source, Tag tag, Status & status) const
{
    int flag;
    MPI_CHECK_SELF(MPI_Iprobe(source, tag.value(), this->comm_, &flag, &status.native()));
    return flag != 0;
}

template <typename T>
inline Status
Communicator::mrecv(T * values, int n, Message & message)
{
    assert(message.is_valid());
    assert(n >= 0);
    assert(n == 0 || values != nullptr);

    Status status;
    MPI_CHECK_SELF(MPI_Mrecv(values, n, mpi_datatype<T>(), &message.native(), &status.native()));
    return status;
}

template <typename T, typename A>
inline Status
Communicator::mrecv(std::vector<T, A> & values, Message & message, Status status)
{
    auto size = status.count<T>();
    assert(size >= 0);
    values.resize(size);
    return mrecv(values.empty() ? nullptr : values.data(), size, message);
}

inline Status
Communicator::mrecv(Message & message)
{
    assert(message.is_valid());
    Status status;
    MPI_CHECK_SELF(MPI_Mrecv(MPI_BOTTOM, 0, MPI_PACKED, &message.native(), &status.native()));
    return status;
}

inline std::tuple<Message, Status>
Communicator::mprobe(int source, Tag tag) const
{
    Message message;
    Status status;
    MPI_CHECK_SELF(
        MPI_Mprobe(source, tag.value(), this->comm_, &message.native(), &status.native()));
    return { message, status };
}

template <typename T>
inline Request
Communicator::imrecv(T * values, int n, Message & message)
{
    Request request;
    MPI_CHECK_SELF(MPI_Imrecv(values, n, mpi_datatype<T>(), &message.native(), &request.native()));
    return request;
}

template <typename T, typename A>
inline Request
Communicator::imrecv(std::vector<T, A> & values, Message & message, Status status)
{
    auto size = status.count<T>();
    assert(size >= 0);
    values.resize(size);
    return imrecv(values.empty() ? nullptr : values.data(), size, message);
}

inline Request
Communicator::imrecv(Message & message)
{
    assert(message.is_valid());
    Request request;
    MPI_CHECK_SELF(MPI_Imrecv(MPI_BOTTOM, 0, MPI_PACKED, &message.native(), &request.native()));
    return request;
}

inline std::optional<std::tuple<Message, Status>>
Communicator::improbe(int source, Tag tag) const
{
    int flag;
    Message message;
    Status status;
    MPI_CHECK_SELF(
        MPI_Improbe(source, tag.value(), this->comm_, &flag, &message.native(), &status.native()));
    if (flag == 0)
        return std::nullopt;
    else
        return { { message, status } };
}

// Barrier

inline void
Communicator::barrier() const
{
    MPI_CHECK_SELF(MPI_Barrier(this->comm_));
}

inline Request
Communicator::ibarrier() const
{
    Request request;
    MPI_CHECK_SELF(MPI_Ibarrier(this->comm_, &request.native()));
    return request;
}

// Broadcast

template <typename T>
inline void
Communicator::broadcast(T & value, int root) const
{
    broadcast(&value, 1, root);
}

template <typename T>
inline void
Communicator::broadcast(std::vector<T> & value, int root) const
{
    if (size() < 2)
        return;

    Tag tag(0);
    if (rank() == root) {
        for (int i = 0; i < size(); ++i) {
            if (i != root)
                send(i, tag, value.data(), value.size());
        }
    }
    else
        recv(root, tag, value);
}

template <typename T>
inline void
Communicator::broadcast(T * values, int n, int root) const
{
    MPI_CHECK_SELF(MPI_Bcast(values, n, mpi_datatype<T>(), root, this->comm_));
}

template <typename KEY, typename VALUE>
inline void
Communicator::broadcast(std::map<KEY, VALUE> & map, int root) const
{
    auto n = map.size();
    broadcast(n, root);
    Tag tag(0);
    if (rank() == root) {
        for (const auto & [key, value] : map) {
            for (int i = 0; i < size(); ++i) {
                if (i != root) {
                    send(i, tag, key);
                    send(i, tag, value);
                }
            }
        }
    }
    else {
        for (std::size_t i = 0; i < n; i++) {
            KEY key;
            recv(root, tag, key);
            VALUE value;
            recv(root, tag, value);
            map[key] = value;
        }
    }
}

template <>
inline void
Communicator::broadcast(std::string & value, int root) const
{
    if (size() < 2)
        return;

    Tag tag(0);
    if (rank() == root) {
        for (int i = 0; i < size(); ++i) {
            if (i != root)
                send(i, tag, value.data(), value.size());
        }
    }
    else {
        std::vector<char> str;
        recv(root, tag, str);
        value.assign(str.begin(), str.end());
    }
}

template <typename T>
inline Request
Communicator::ibroadcast(T & value, int root) const
{
    return ibroadcast(&value, 1, root);
}

template <typename T>
inline Request
Communicator::ibroadcast(std::vector<T> & value, int root) const
{
    return ibroadcast(value.data(), value.size(), root);
}

template <typename T>
inline Request
Communicator::ibroadcast(T * values, int n, int root) const
{
    Request request;
    MPI_CHECK_SELF(MPI_Ibcast(values, n, mpi_datatype<T>(), root, this->comm_, &request.native()));
    return request;
}

// Gather

template <typename T>
inline void
Communicator::gather(const T & in_value, T * out_values, int root) const
{
    assert(out_values || (rank() != root));
    gather(&in_value, 1, out_values, root);
}

template <typename T>
inline void
Communicator::gather(const T & in_value, std::vector<T> & out_values, int root) const
{
    if (rank() == root)
        out_values.resize(size());
    gather(in_value, out_values.data(), root);
}

template <typename T>
inline void
Communicator::gather(const T * in_values, int n, T * out_values, int root) const
{
    auto type = mpi_datatype<T>();
    MPI_CHECK_SELF(
        MPI_Gather(const_cast<T *>(in_values), n, type, out_values, n, type, root, this->comm_));
}

template <typename T>
inline void
Communicator::gather(const T * in_values, int n, std::vector<T> & out_values, int root) const
{
    if (rank() == root)
        out_values.resize(size() * (std::size_t) n);
    gather(in_values, n, out_values.data(), root);
}

template <typename T>
inline void
Communicator::gather(const std::vector<T> & in_values,
                     std::vector<T> & out_values,
                     const std::vector<int> & out_counts,
                     const std::vector<int> & out_offsets,
                     int root) const
{
    assert(static_cast<int>(out_counts.size()) == size());
    assert(static_cast<int>(out_offsets.size()) == size());
    int n_out_vals = 0;
    for (std::size_t i = 0; i < out_counts.size(); i++)
        n_out_vals += out_counts[i];
    out_values.resize(n_out_vals);
    MPI_CHECK_SELF(MPI_Gatherv(in_values.data(),
                               in_values.size(),
                               mpi_datatype<T>(),
                               out_values.data(),
                               out_counts.data(),
                               out_offsets.data(),
                               mpi_datatype<T>(),
                               root,
                               this->comm_));
}

template <typename T>
inline Request
Communicator::igather(const T & in_value, T * out_values, int root) const
{
    return igather(&in_value, 1, out_values, root);
}

template <typename T>
inline Request
Communicator::igather(const T & in_value, std::vector<T> & out_values, int root) const
{
    if (rank() == root)
        out_values.resize(size());
    return igather(&in_value, 1, out_values.data(), root);
}

template <typename T>
inline Request
Communicator::igather(const T * in_values, int n, T * out_values, int root) const
{
    Request request;
    auto type = mpi_datatype<T>();
    MPI_CHECK_SELF(MPI_Igather(const_cast<T *>(in_values),
                               n,
                               type,
                               out_values,
                               n,
                               type,
                               root,
                               this->comm_,
                               &request.native()));
    return request;
}

template <typename T>
inline Request
Communicator::igather(const T * in_values, int n, std::vector<T> & out_values, int root) const
{
    if (rank() == root)
        out_values.resize(size() * (std::size_t) n);
    return igather(in_values, n, out_values.data(), root);
}

template <typename T>
inline Request
Communicator::igather(const std::vector<T> & in_values,
                      std::vector<T> & out_values,
                      const std::vector<int> & counts,
                      const std::vector<int> & offsets,
                      int root) const
{
    assert(static_cast<int>(counts.size()) == size());
    assert(static_cast<int>(offsets.size()) == size());
    if (this->rank() == root) {
        int n_out_vals = 0;
        for (std::size_t i = 0; i < counts.size(); i++)
            n_out_vals += counts[i];
        out_values.resize(n_out_vals);
    }
    Request request;
    MPI_CHECK_SELF(MPI_Igatherv(in_values.data(),
                                in_values.size(),
                                mpi_datatype<T>(),
                                out_values.data(),
                                counts.data(),
                                offsets.data(),
                                mpi_datatype<T>(),
                                root,
                                this->comm_,
                                &request.native()));
    return request;
}

template <typename T>
inline void
Communicator::all_gather(const T * in_value, int n, T * out_values, int m) const
{
    MPI_CHECK_SELF(MPI_Allgather(in_value,
                                 n,
                                 mpi_datatype<T>(),
                                 out_values,
                                 m,
                                 mpi_datatype<T>(),
                                 this->comm_));
}

template <typename T>
inline void
Communicator::all_gather(const T & in_value, std::vector<T> & out_values) const
{
    out_values.resize(this->size());
    all_gather(&in_value, 1, out_values.data(), 1);
}

template <typename T>
inline void
Communicator::all_gather(const std::vector<T> & in_values, std::vector<T> & out_values) const
{
    if (size() < 2)
        out_values = in_values;
    else {
        std::vector<int> n;
        int sz = in_values.size();
        all_gather(sz, n);
        std::vector<int> offsets(size());
        offsets[0] = 0;
        for (std::size_t i = 0; i < n.size() - 1; i++)
            offsets[i + 1] = offsets[i] + n[i];
        all_gather(in_values, out_values, n, offsets);
    }
}

template <typename T>
inline void
Communicator::all_gather(const std::vector<T> & in_values,
                         std::vector<T> & out_values,
                         const std::vector<int> & out_counts,
                         const std::vector<int> & out_offsets) const
{
    assert(static_cast<int>(out_counts.size()) == size());
    assert(static_cast<int>(out_offsets.size()) == size());
    int n_out_vals = 0;
    for (std::size_t i = 0; i < out_counts.size(); i++)
        n_out_vals += out_counts[i];
    out_values.resize(n_out_vals);
    MPI_CHECK_SELF(MPI_Allgatherv(in_values.data(),
                                  in_values.size(),
                                  mpi_datatype<T>(),
                                  out_values.data(),
                                  out_counts.data(),
                                  out_offsets.data(),
                                  mpi_datatype<T>(),
                                  this->comm_));
}

template <typename T>
inline Request
Communicator::iall_gather(const T * in_value, int n, T * out_values, int m) const
{
    Request request;
    MPI_CHECK_SELF(MPI_Iallgather(in_value,
                                  n,
                                  mpi_datatype<T>(),
                                  out_values,
                                  m,
                                  mpi_datatype<T>(),
                                  this->comm_,
                                  &request.native()));
    return request;
}

template <typename T>
inline Request
Communicator::iall_gather(const T & in_value, std::vector<T> & out_values) const
{
    out_values.resize(this->size());
    return iall_gather(&in_value, 1, out_values.data(), 1);
}

template <typename T>
inline Request
Communicator::iall_gather(const std::vector<T> & in_values,
                          std::vector<T> & out_values,
                          const std::vector<int> & out_counts,
                          const std::vector<int> & out_offsets) const
{
    assert(static_cast<int>(out_counts.size()) == size());
    assert(static_cast<int>(out_offsets.size()) == size());
    int n_out_vals = 0;
    for (std::size_t i = 0; i < out_counts.size(); i++)
        n_out_vals += out_counts[i];
    out_values.resize(n_out_vals);
    Request request;
    MPI_CHECK_SELF(MPI_Iallgatherv(in_values.data(),
                                   in_values.size(),
                                   mpi_datatype<T>(),
                                   out_values.data(),
                                   out_counts.data(),
                                   out_offsets.data(),
                                   mpi_datatype<T>(),
                                   this->comm_,
                                   &request.native()));
    return request;
}

// Scatter

template <typename T>
inline void
Communicator::scatter(const T * in_values, T & out_value, int root) const
{
    scatter(in_values, &out_value, 1, root);
}

template <typename T>
inline void
Communicator::scatter(const std::vector<T> & in_values, T & out_value, int root) const
{
    scatter(in_values.data(), &out_value, 1, root);
}

template <typename T>
inline void
Communicator::scatter(const T * in_values, T * out_values, int n, int root) const
{
    auto type = mpi_datatype<T>();
    MPI_CHECK_SELF(
        MPI_Scatter(const_cast<T *>(in_values), n, type, out_values, n, type, root, this->comm_));
}

template <typename T>
inline void
Communicator::scatter(const std::vector<T> & in_values, T * out_values, int n, int root) const
{
    scatter(in_values.data(), out_values, n, root);
}

template <typename T>
inline Request
Communicator::iscatter(const T * in_values, T & out_value, int root) const
{
    return iscatter(in_values, &out_value, 1, root);
}

template <typename T>
inline Request
Communicator::iscatter(const std::vector<T> & in_values, T & out_value, int root) const
{
    return iscatter(in_values.data(), &out_value, 1, root);
}

template <typename T>
inline Request
Communicator::iscatter(const T * in_values, T * out_values, int n, int root) const
{
    Request request;
    auto type = mpi_datatype<T>();
    MPI_CHECK_SELF(MPI_Iscatter(const_cast<T *>(in_values),
                                n,
                                type,
                                out_values,
                                n,
                                type,
                                root,
                                this->comm_,
                                &request.native()));
    return request;
}

template <typename T>
inline Request
Communicator::iscatter(const std::vector<T> & in_values, T * out_values, int n, int root) const
{
    return iscatter(in_values.data(), out_values, n, root);
}

template <typename T>
inline Request
Communicator::iscatter(const std::vector<T> & in_values,
                       const std::vector<int> & counts,
                       const std::vector<int> & offsets,
                       std::vector<T> & out_values,
                       int root) const
{
    assert(static_cast<int>(counts.size()) == size());
    assert(static_cast<int>(offsets.size()) == size());
    out_values.resize(counts[this->rank()]);
    Request request;
    MPI_CHECK_SELF(MPI_Iscatterv(in_values.data(),
                                 counts.data(),
                                 offsets.data(),
                                 mpi_datatype<T>(),
                                 out_values.data(),
                                 out_values.size(),
                                 mpi_datatype<T>(),
                                 root,
                                 this->comm_,
                                 &request.native()));
    return request;
}

// Reduce

template <typename T, typename Op>
inline void
Communicator::reduce(const T * in_values, int n, T * out_values, Op, int root) const
{
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Reduce(const_cast<T *>(in_values),
                              out_values,
                              n,
                              mpi_datatype<T>(),
                              mpi_op,
                              root,
                              this->comm_));
}

template <typename T, typename Op>
inline void
Communicator::reduce(std::vector<T> const & in_values,
                     std::vector<T> & out_values,
                     Op op,
                     int root) const
{
    if (root == rank())
        out_values.resize(in_values.size());
    reduce(in_values.data(), in_values.size(), out_values.data(), op, root);
}

template <typename T, typename Op>
inline void
Communicator::reduce(const T & in_value, T & out_value, Op op, int root) const
{
    reduce(&in_value, 1, &out_value, op, root);
}

template <typename T, typename Op>
inline void
Communicator::reduce(int n, T * values, Op, int root) const
{
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    if (rank() == root)
        MPI_CHECK_SELF(
            MPI_Reduce(MPI_IN_PLACE, values, n, mpi_datatype<T>(), mpi_op, root, this->comm_));
    else
        MPI_CHECK_SELF(MPI_Reduce(values, NULL, n, mpi_datatype<T>(), mpi_op, root, this->comm_));
}

template <typename T, typename Op>
inline void
Communicator::reduce(std::vector<T> & values, Op op, int root) const
{
    reduce(values.size(), values.data(), op, root);
}

template <typename T, typename Op>
inline void
Communicator::reduce(T & out_value, Op op, int root) const
{
    reduce(1, &out_value, op, root);
}

template <typename T, typename Op>
inline Request
Communicator::ireduce(const T * in_values, int n, T * out_values, Op, int root) const
{
    Request request;
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Ireduce(const_cast<T *>(in_values),
                               out_values,
                               n,
                               mpi_datatype<T>(),
                               mpi_op,
                               root,
                               this->comm_,
                               &request.native()));
    return request;
}

template <typename T, typename Op>
inline Request
Communicator::ireduce(const std::vector<T> & in_values,
                      std::vector<T> & out_values,
                      Op op,
                      int root) const
{
    assert(in_values.size() == out_values.size());
    return ireduce(in_values.data(), in_values.size(), out_values.data(), op, root);
}

template <typename T, typename Op>
inline Request
Communicator::ireduce(const T & in_value, T & out_value, Op op, int root) const
{
    return ireduce(&in_value, 1, &out_value, op, root);
}

// All reduce

template <typename T, typename Op>
inline void
Communicator::all_reduce(const T * in_values, int n, T * out_values, Op) const
{
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Allreduce(const_cast<T *>(in_values),
                                 out_values,
                                 n,
                                 mpi_datatype<T>(),
                                 mpi_op,
                                 this->comm_));
}

template <typename T, typename Op>
inline void
Communicator::all_reduce(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const
{
    assert(in_values.size() == out_values.size());
    all_reduce(in_values.data(), in_values.size(), out_values.data(), op);
}

template <typename T, typename Op>
inline void
Communicator::all_reduce(const T & in_value, T & out_value, Op op) const
{
    all_reduce(&in_value, 1, &out_value, op);
}

template <typename T, typename Op>
inline void
Communicator::all_reduce(T & in_value, Op op) const
{
    T out_value;
    all_reduce(&in_value, 1, &out_value, op);
    in_value = out_value;
}

template <typename T, typename Op>
inline void
Communicator::all_reduce(int n, T * values, Op) const
{
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Allreduce(MPI_IN_PLACE, values, n, mpi_datatype<T>(), mpi_op, this->comm_));
}

template <typename T, typename Op>
inline void
Communicator::all_reduce(std::vector<T> & values, Op op) const
{
    all_reduce(values.size(), values.data(), op);
}

template <typename T, typename Op>
inline Request
Communicator::iall_reduce(const T * in_values, int n, T * out_values, Op) const
{
    Request request;
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Iallreduce(const_cast<T *>(in_values),
                                  out_values,
                                  n,
                                  mpi_datatype<T>(),
                                  mpi_op,
                                  this->comm_,
                                  &request.native()));
    return request;
}

template <typename T, typename Op>
inline Request
Communicator::iall_reduce(const std::vector<T> & in_values,
                          std::vector<T> & out_values,
                          Op op) const
{
    assert(in_values.size() == out_values.size());
    return iall_reduce(in_values.data(), in_values.size(), out_values.data(), op);
}

template <typename T, typename Op>
inline Request
Communicator::iall_reduce(const T & in_value, T & out_value, Op op) const
{
    return iall_reduce(&in_value, 1, &out_value, op);
}

template <typename T>
inline void
Communicator::all_to_all(const T * in_values, int n, T * out_values, int m) const
{
    MPI_CHECK_SELF(MPI_Alltoall(in_values,
                                n,
                                mpi_datatype<T>(),
                                out_values,
                                m,
                                mpi_datatype<T>(),
                                this->comm_));
}

template <typename T>
inline void
Communicator::all_to_all(const std::vector<T> & in_values, std::vector<T> & out_values) const
{
    assert(static_cast<int>(in_values.size()) == size());
    out_values.resize(size());
    all_to_all(in_values.data(), 1, out_values.data(), 1);
}

template <typename T>
inline void
Communicator::all_to_all(const std::vector<std::vector<T>> & in_values,
                         std::vector<T> & out_values) const
{
    std::vector<int> in_count(size(), 0);
    for (std::size_t i = 0; i < in_values.size(); i++)
        in_count[i] = in_values[i].size();
    std::vector<int> out_count(size(), 0);
    all_to_all(in_count, out_count);

    std::vector<int> in_offsets(size());
    in_offsets[0] = 0;
    for (std::size_t i = 0; i < in_count.size() - 1; i++)
        in_offsets[i + 1] = in_offsets[i] + in_count[i];
    std::size_t n_send_vals = 0;
    for (std::size_t i = 0; i < in_count.size(); i++)
        n_send_vals += in_count[i];

    std::vector<int> out_offsets(size());
    out_offsets[0] = 0;
    for (std::size_t i = 0; i < out_count.size() - 1; i++)
        out_offsets[i + 1] = out_offsets[i] + out_count[i];

    std::vector<T> in_buffer;
    in_buffer.reserve(n_send_vals);
    for (auto & vec : in_values)
        for (auto & v : vec)
            in_buffer.push_back(v);

    all_to_all(in_buffer, in_count, in_offsets, out_values, out_count, out_offsets);
}

template <typename T>
inline void
Communicator::all_to_all(const std::vector<T> & in_values,
                         const std::vector<int> & in_counts,
                         const std::vector<int> & in_offsets,
                         std::vector<T> & out_values,
                         const std::vector<int> & out_counts,
                         const std::vector<int> & out_offsets) const
{
    assert(static_cast<int>(in_counts.size()) == size());
    assert(static_cast<int>(in_offsets.size()) == size());
    assert(static_cast<int>(out_counts.size()) == size());
    assert(static_cast<int>(out_offsets.size()) == size());
    int n_receive_vals = 0;
    for (std::size_t i = 0; i < out_counts.size(); i++)
        n_receive_vals += out_counts[i];
    out_values.resize(n_receive_vals);
    MPI_CHECK_SELF(MPI_Alltoallv(in_values.data(),
                                 in_counts.data(),
                                 in_offsets.data(),
                                 mpi_datatype<T>(),
                                 out_values.data(),
                                 out_counts.data(),
                                 out_offsets.data(),
                                 mpi_datatype<T>(),
                                 this->comm_));
}

template <typename T>
inline Request
Communicator::iall_to_all(const T * in_values, int n, T * out_values, int m) const
{
    Request request;
    MPI_CHECK_SELF(MPI_Ialltoall(in_values,
                                 n,
                                 mpi_datatype<T>(),
                                 out_values,
                                 m,
                                 mpi_datatype<T>(),
                                 this->comm_,
                                 &request.native()));
    return request;
}

template <typename T>
inline Request
Communicator::iall_to_all(const std::vector<T> & in_values, std::vector<T> & out_values) const
{
    assert(static_cast<int>(in_values.size()) == size());
    out_values.resize(size());
    return iall_to_all(in_values.data(), 1, out_values.data(), 1);
}

template <typename T>
inline Request
Communicator::iall_to_all(const std::vector<T> & in_values,
                          const std::vector<int> & in_counts,
                          const std::vector<int> & in_offsets,
                          std::vector<T> & out_values,
                          const std::vector<int> & out_counts,
                          const std::vector<int> & out_offsets) const
{
    assert(static_cast<int>(in_counts.size()) == size());
    assert(static_cast<int>(in_offsets.size()) == size());
    assert(static_cast<int>(out_counts.size()) == size());
    assert(static_cast<int>(out_offsets.size()) == size());
    int n_receive_vals = 0;
    for (std::size_t i = 0; i < out_counts.size(); i++)
        n_receive_vals += out_counts[i];
    out_values.resize(n_receive_vals);
    Request request;
    MPI_CHECK_SELF(MPI_Ialltoallv(in_values.data(),
                                  in_counts.data(),
                                  in_offsets.data(),
                                  mpi_datatype<T>(),
                                  out_values.data(),
                                  out_counts.data(),
                                  out_offsets.data(),
                                  mpi_datatype<T>(),
                                  this->comm_,
                                  &request.native()));
    return request;
}

inline Communicator
Communicator::split(int color, int key) const
{
    MPI_Comm new_comm;
    MPI_CHECK_SELF(MPI_Comm_split(this->comm_, color, key, &new_comm));
    return { new_comm };
}

inline Communicator
Communicator::split_type(CommType split_type, int key, Info info) const
{
    MPI_Comm new_comm;
    MPI_CHECK_SELF(MPI_Comm_split_type(this->comm_,
                                       static_cast<int>(split_type),
                                       key,
                                       info.native(),
                                       &new_comm));
    return { new_comm };
}

// Scan

template <typename T, typename Op>
inline void
Communicator::scan(const T * in_values, int n, T * out_values, Op) const
{
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Scan(const_cast<T *>(in_values),
                            out_values,
                            n,
                            mpi_datatype<T>(),
                            mpi_op,
                            this->comm_));
}

template <typename T, typename Op>
inline void
Communicator::scan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const
{
    assert(in_values.size() == out_values.size());
    scan(in_values.data(), in_values.size(), out_values.data(), op);
}

template <typename T, typename Op>
inline void
Communicator::scan(const T & in_value, T & out_value, Op op) const
{
    scan(&in_value, 1, &out_value, op);
}

template <typename T, typename Op>
inline Request
Communicator::iscan(const T * in_values, int n, T * out_values, Op) const
{
    Request request;
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Iscan(const_cast<T *>(in_values),
                             out_values,
                             n,
                             mpi_datatype<T>(),
                             mpi_op,
                             this->comm_,
                             &request.native()));
    return request;
}

template <typename T, typename Op>
inline Request
Communicator::iscan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const
{
    assert(in_values.size() == out_values.size());
    return iscan(in_values.data(), in_values.size(), out_values.data(), op);
}

template <typename T, typename Op>
inline Request
Communicator::iscan(const T & in_value, T & out_value, Op op) const
{
    return iscan(&in_value, 1, &out_value, op);
}

// Exscan

template <typename T, typename Op>
inline void
Communicator::exscan(const T * in_values, int n, T * out_values, Op) const
{
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Exscan(const_cast<T *>(in_values),
                              out_values,
                              n,
                              mpi_datatype<T>(),
                              mpi_op,
                              this->comm_));
}

template <typename T, typename Op>
inline void
Communicator::exscan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const
{
    assert(in_values.size() == out_values.size());
    exscan(in_values.data(), in_values.size(), out_values.data(), op);
}

template <typename T, typename Op>
inline void
Communicator::exscan(const T & in_value, T & out_value, Op op) const
{
    exscan(&in_value, 1, &out_value, op);
}

template <typename T, typename Op>
inline Request
Communicator::iexscan(const T * in_values, int n, T * out_value, Op) const
{
    Request request;
    auto mpi_op = op::provider<T, Op, op::Operation<Op, T>::is_native::value>::op();
    MPI_CHECK_SELF(MPI_Iexscan(const_cast<T *>(in_values),
                               out_value,
                               n,
                               mpi_datatype<T>(),
                               mpi_op,
                               this->comm_,
                               &request.native()));
    return request;
}

template <typename T, typename Op>
inline Request
Communicator::iexscan(const std::vector<T> & in_values, std::vector<T> & out_values, Op op) const
{
    assert(in_values.size() == out_values.size());
    return iexscan(in_values.data(), in_values.size(), out_values.data(), op);
}

template <typename T, typename Op>
inline Request
Communicator::iexscan(const T & in_value, T & out_value, Op op) const
{
    return iexscan(&in_value, 1, &out_value, op);
}

//

template <typename T>
    requires std::copyable<T>
inline std::optional<T>
Communicator::attr(Key key) const
{
    T * val = nullptr;
    int flag = 0;
    MPI_CHECK_SELF(MPI_Comm_get_attr(this->comm_, key.value(), &val, &flag));
    if (flag)
        return *val;
    else
        return std::nullopt;
}

template <typename T>
    requires std::copyable<T>
inline void
Communicator::set_attr(Key key, const T & val)
{
    MPI_CHECK_SELF(MPI_Comm_set_attr(this->comm_, key.value(), const_cast<T *>(&val)));
}

inline void
Communicator::delete_attr(Key key)
{
    MPI_CHECK_SELF(MPI_Comm_delete_attr(this->comm_, key.value()));
}

inline void
Communicator::set_info(const Info & info) const
{
    MPI_CHECK_SELF(MPI_Comm_set_info(this->comm_, info.native()));
}

inline Info
Communicator::info() const
{
    MPI_Info info;
    MPI_CHECK_SELF(MPI_Comm_get_info(this->comm_, &info));
    return Info(info);
}

inline void
Communicator::set_name(const char * name) const
{
    MPI_CHECK_SELF(MPI_Comm_set_name(this->comm_, name));
}

inline std::string
Communicator::name() const
{
    char nm[MPI_MAX_OBJECT_NAME];
    int len;
    MPI_CHECK_SELF(MPI_Comm_get_name(this->comm_, nm, &len));
    return std::string(nm);
}

inline Communicator::ComparisonResult
Communicator::compare(const Communicator & c1, const Communicator & c2)
{
    int result;
    MPI_CHECK(MPI_Comm_compare(c1.comm_, c2.comm_, &result));
    return static_cast<ComparisonResult>(result);
}

inline void
Communicator::abort(int errcode) const
{
    MPI_Abort(this->comm_, errcode);
}

inline Communicator::operator MPI_Comm() const
{
    return this->comm_;
}

inline Communicator::operator bool() const
{
    return is_valid();
}

inline void
Communicator::set_error_handler()
{
#if (MPI_VERSION >= 2)
    MPI_Comm_set_errhandler(this->comm_, MPI_ERRORS_RETURN);
#else
    MPI_Errhandler_set(this->comm, MPI_ERRORS_RETURN);
#endif
}

//

inline CartesianCommunicator::CartesianCommunicator(MPI_Comm comm) : Communicator(comm) {}

inline int
CartesianCommunicator::dimensions() const
{
    int dims;
    MPI_CHECK_SELF(MPI_Cartdim_get(this->comm_, &dims));
    return dims;
}

template <typename... ARGS>
inline int
CartesianCommunicator::rank(ARGS... args) const
{
    static_assert(all_integral<ARGS...>::value,
                  "CartesianCommunicator::rank: All parameters must be of integral type");
    int coords[] = { static_cast<int>(args)... };
    int rank;
    MPI_CHECK_SELF(MPI_Cart_rank(this->comm_, coords, &rank));
    return rank;
}

inline std::vector<int>
CartesianCommunicator::coords(int rank) const
{
    auto dims = dimensions();
    std::vector<int> coords(dims);
    MPI_CHECK_SELF(MPI_Cart_coords(this->comm_, rank, dims, coords.data()));
    return coords;
}

} // namespace mpicpp_lite
