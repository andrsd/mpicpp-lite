#include "gmock/gmock.h"
#include "mpicpp-lite/mpicpp-lite.h"
#include <numeric>

using namespace mpicpp_lite;
using namespace testing;

TEST(MPITest, duplicate)
{
    Communicator comm;
    auto dup = comm.duplicate();
    EXPECT_EQ(comm.size(), dup.size());
}

TEST(MPITest, name)
{
    Communicator comm;
    auto dup = comm.duplicate();
    dup.set_name("test-comm");
    EXPECT_EQ(dup.name(), "test-comm");
    dup.free();
}

TEST(MPITest, compare)
{
    Communicator comm;
    EXPECT_EQ(Communicator::compare(comm, comm), Communicator::IDENTICAL);

    auto dup = comm.duplicate();
    EXPECT_EQ(Communicator::compare(comm, dup), Communicator::CONGRUENT);
    dup.free();
}

TEST(MPITest, info)
{
    Communicator comm;
    auto dup = comm.duplicate();

    Info info;
    info.set("key1", "val1");

    dup.set_info(info);

    auto info_back = dup.info();
    EXPECT_TRUE(info_back.is_valid());

    dup.free();
}

TEST(MPITest, duplicate_with_info)
{
    Communicator comm;
    Info info;
    info.set("key1", "val1");

    auto dup = comm.duplicate(info);
    EXPECT_EQ(comm.size(), dup.size());
    EXPECT_TRUE(dup.is_valid());
    dup.free();
}

TEST(MPITest, iduplicate)
{
    Communicator comm;
    auto [dup, req] = comm.iduplicate();

    wait(req);

    EXPECT_EQ(comm.size(), dup.size());
    EXPECT_TRUE(dup.is_valid());
    dup.free();
}

TEST(MPITest, iduplicate_with_info)
{
    Communicator comm;
    Info info;
    info.set("key1", "val1");

#if (MPI_VERSION >= 4)
    auto [dup, req] = comm.iduplicate(info);

    wait(req);

    EXPECT_EQ(comm.size(), dup.size());
    EXPECT_TRUE(dup.is_valid());
    dup.free();
#else
    EXPECT_THROW(comm.iduplicate(info), std::runtime_error);
#endif
}

TEST(MPITest, status_cancel)
{
    Communicator comm;
    int val = 0;
    Tag tag(9999);
    auto req = comm.irecv(comm.rank(), tag, val);

    req.cancel();

    Status status = wait(req);
    EXPECT_TRUE(status.is_cancelled());
}

TEST(MPITest, send_recv_api)
{
    Communicator comm;
    if (comm.size() < 2)
        return;

    Tag send_tag(100), recv_tag(200);
    if (comm.rank() == 0) {
        int val_send = 123;
        int val_recv = 0;
        auto status = comm.send_recv(1, send_tag, val_send, 1, recv_tag, val_recv);
        EXPECT_EQ(val_recv, 456);
        EXPECT_EQ(status.source(), 1);
        EXPECT_EQ(status.tag(), recv_tag);
    }
    else if (comm.rank() == 1) {
        int val_send = 456;
        int val_recv = 0;
        auto status = comm.send_recv(0, recv_tag, val_send, 0, send_tag, val_recv);
        EXPECT_EQ(val_recv, 123);
        EXPECT_EQ(status.source(), 0);
        EXPECT_EQ(status.tag(), send_tag);
    }
}

TEST(MPITest, isend_recv_api)
{
    Communicator comm;
#if (MPI_VERSION >= 4)
    if (comm.size() < 2)
        return;

    Tag send_tag(300), recv_tag(400);
    if (comm.rank() == 0) {
        int val_send = 789;
        int val_recv = 0;
        auto req = comm.isend_recv(1, send_tag, val_send, 1, recv_tag, val_recv);
        wait(req);
        EXPECT_EQ(val_recv, 999);
    }
    else if (comm.rank() == 1) {
        int val_send = 999;
        int val_recv = 0;
        auto req = comm.isend_recv(0, recv_tag, val_send, 0, send_tag, val_recv);
        wait(req);
        EXPECT_EQ(val_recv, 789);
    }
#else
    Tag send_tag(300), recv_tag(400);
    int val_send = 789;
    int val_recv = 0;
    EXPECT_THROW(comm.isend_recv(0, send_tag, val_send, 0, recv_tag, val_recv), std::runtime_error);
#endif
}

TEST(MPITest, get_version)
{
    auto [major, minor] = mpicpp_lite::version();
    EXPECT_GE(major, 1);
    EXPECT_GE(minor, 0);
}

TEST(MPITest, error)
{
    Communicator comm;
    if (comm.size() > 1)
        return;

    comm.set_error_handler();
    auto ierr = MPI_Bcast(nullptr, 0, MPI_INT, -1, MPI_COMM_WORLD);
    EXPECT_DEATH(mpicpp_lite::internal::check_mpi_error(comm, ierr, "myfile.cpp", 123),
                 "\\[ERROR\\] MPI error [0-9]+ at myfile.cpp:123:.+[Ii]nvalid root");
}

TEST(MPITest, error_message)
{
    Communicator comm;
    comm.set_error_handler();
    auto ierr = MPI_Bcast(nullptr, 0, MPI_INT, -1, MPI_COMM_WORLD);
    auto msg = error_message(error_class(ierr));
    EXPECT_THAT(msg, MatchesRegex(".*[Ii]nvalid root"));
}

TEST(MPITest, abort)
{
    Communicator comm;
    if (comm.size() > 1)
        return;

    EXPECT_DEATH(comm.abort(255), "");
}

TEST(MPITest, size_rank)
{
    int sz, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    Communicator comm;
    EXPECT_EQ(comm.size(), sz);
    EXPECT_EQ(comm.rank(), rank);
}

TEST(MPITest, barrier)
{
    Communicator comm;
    comm.barrier();
}

TEST(MPITest, ibarrier)
{
    Communicator comm;
    auto req = comm.ibarrier();
    wait(req);
}

TEST(MPITest, send_recv_int)
{
    Communicator comm;
    int n_mpis = comm.size();
    if (n_mpis == 1)
        return;

    Tag tag(1234);
    if (comm.rank() == 0) {
        for (int i = 1; i < n_mpis; i++) {
            int val;
            auto status = comm.recv(i, tag, val);
            EXPECT_EQ(val, i * 4);
            EXPECT_EQ(status.tag(), tag);
            EXPECT_EQ(status.source(), i);
            EXPECT_EQ(status.error(), 0);
        }
    }
    else {
        int number = 4 * comm.rank();
        comm.send(0, tag, number);
    }
}

TEST(MPITest, send_recv_bool)
{
    Communicator comm;
    int n_mpis = comm.size();
    if (n_mpis == 1)
        return;

    Tag tag(1234);
    if (comm.rank() == 0) {
        for (int i = 1; i < n_mpis; i++) {
            bool val;
            auto status = comm.recv(i, tag, val);
            EXPECT_EQ(val, i % 2 == 0);
            EXPECT_EQ(status.tag(), tag);
            EXPECT_EQ(status.source(), i);
            EXPECT_EQ(status.error(), 0);
        }
    }
    else {
        bool val = comm.rank() % 2 == 0;
        comm.send(0, tag, val);
    }
}

TEST(MPITest, send_recv)
{
    Communicator comm;
    int n_mpis = comm.size();
    if (n_mpis == 1)
        return;

    Tag tag;
    if (comm.rank() == 0) {
        for (int i = 1; i < n_mpis; i++) {
            auto status = comm.recv(i, tag);
            EXPECT_EQ(status.source(), i);
            EXPECT_EQ(status.tag(), tag);
        }
    }
    else
        comm.send(0, tag);
}

TEST(MPITest, send_recv_arr_int)
{
    Communicator comm;
    int n_mpis = comm.size();
    if (n_mpis == 1)
        return;

    Tag tag;
    if (comm.rank() == 0) {
        for (int i = 1; i < n_mpis; i++) {
            std::vector<int> arr;
            auto status = comm.recv(i, tag, arr);
            auto sz = arr.size();
            EXPECT_EQ(sz, i);
            for (std::size_t j = 0; j < sz; j++)
                EXPECT_EQ(arr[j], 2 * j);
            EXPECT_EQ(status.source(), i);
            EXPECT_EQ(status.tag(), tag);
        }
    }
    else {
        int n = comm.rank();
        std::vector<int> arr;
        arr.resize(n);
        for (int i = 0; i < n; i++)
            arr[i] = 2 * i;
        comm.send(0, tag, arr);
    }
}

TEST(MPITest, send_recv_empty_std_vector)
{
    Communicator comm;
    int n_mpis = comm.size();
    if (n_mpis == 1)
        return;

    Tag tag(1234);
    if (comm.rank() == 0) {
        for (int i = 1; i < n_mpis; i++) {
            std::vector<int> arr;
            auto status = comm.recv(i, tag, arr);
            EXPECT_EQ(status.tag(), tag);
            EXPECT_EQ(status.source(), i);
            EXPECT_EQ(status.error(), 0);
        }
    }
    else {
        std::vector<int> arr;
        comm.send(0, tag, arr);
    }
}

TEST(MPITest, send_recv_std_str)
{
    Communicator comm;
    int n_mpis = comm.size();
    if (n_mpis == 1)
        return;

    Tag tag(101);
    std::string str;
    if (comm.rank() == 0) {
        str = "ahoi";
        for (int i = 0; i < comm.size(); i++)
            if (i != 0)
                comm.send(i, tag, str);
    }
    else {
        comm.recv(0, tag, str);
    }
    EXPECT_EQ(str, "ahoi");
}

TEST(MPITest, broadcast)
{
    Communicator comm;

    int number = 0;
    if (comm.rank() == 0)
        number = 1234;
    comm.broadcast(number, 0);
    EXPECT_EQ(number, 1234);
}

TEST(MPITest, broadcast_arr)
{
    Communicator comm;

    std::vector<int> nums;
    nums.resize(10);
    if (comm.rank() == 0) {
        for (int i = 0; i < 10; i++)
            nums[i] = 3 * i;
    }
    comm.broadcast(nums.data(), 10, 0);
    for (std::size_t i = 0; i < 10; i++)
        EXPECT_EQ(nums[i], 3 * i);
}

TEST(MPITest, broadcast_std_vector)
{
    Communicator comm;

    std::vector<int> nums;
    if (comm.rank() == 0) {
        nums.resize(10);
        for (int i = 0; i < 10; i++)
            nums[i] = 3 * i;
    }
    comm.broadcast(nums, 0);
    for (std::size_t i = 0; i < 10; i++)
        EXPECT_EQ(nums[i], 3 * i);
}

TEST(MPITest, broadcast_std_map)
{
    Communicator comm;

    std::map<int, std::string> map;
    if (comm.rank() == 0) {
        map[1] = "apple";
        map[12] = "orange";
        map[30] = "pineapple";
    }
    comm.broadcast(map, 0);

    EXPECT_EQ(map.size(), 3);
    EXPECT_EQ(map[1], "apple");
    EXPECT_EQ(map[12], "orange");
    EXPECT_EQ(map[30], "pineapple");
}

TEST(MPITest, broadcast_str)
{
    Communicator comm;

    std::string str;
    if (comm.rank() == 0) {
        str = "text to bcast";
    }
    comm.broadcast(str, 0);
    EXPECT_EQ(str, "text to bcast");
}

TEST(MPITest, ibroadcast)
{
    Communicator comm;
    int bcast_val = (comm.rank() == 0) ? 555 : 0;
    auto req = comm.ibroadcast(bcast_val, 0);
    wait(req);
    EXPECT_EQ(bcast_val, 555);
}

TEST(MPITest, gather)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int number = comm.rank() * 5;
    std::vector<int> vals;
    comm.gather(number, vals, 0);
    if (comm.rank() == 0) {
        for (int i = 0; i < comm.size(); i++)
            EXPECT_EQ(vals[i], i * 5);
    }
}

TEST(MPITest, gather_n)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int number[2] = { comm.rank() * 5, comm.rank() * 7 };
    std::vector<int> vals;
    comm.gather(number, 2, vals, 0);
    if (comm.rank() == 0) {
        for (int i = 0; i < comm.size(); i++) {
            EXPECT_EQ(vals[2 * i], i * 5);
            EXPECT_EQ(vals[2 * i + 1], i * 7);
        }
    }
}

TEST(MPITest, gather_std_vec)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    std::vector<double> vals;
    if (comm.rank() == 0)
        vals = { 1, 3 };
    else if (comm.rank() == 1)
        vals = { 0, 2, 4 };
    else if (comm.rank() == 2)
        vals = { 5 };
    else if (comm.rank() == 3)
        vals = {};

    std::vector<double> out_vals(6);
    std::vector<int> out_counts = { 2, 3, 1, 0 };
    std::vector<int> out_offsets = { 0, 2, 5, 6 };
    comm.gather(vals, out_vals, out_counts, out_offsets, 0);

    if (comm.rank() == 0) {
        EXPECT_EQ(out_vals.size(), 6);
        EXPECT_THAT(out_vals, ElementsAre(1, 3, 0, 2, 4, 5));
    }
}

TEST(MPITest, igather)
{
    Communicator comm;
    int gather_val = comm.rank();
    std::vector<int> gathered_vals;
    auto req = comm.igather(gather_val, gathered_vals, 0);
    wait(req);
    if (comm.rank() == 0) {
        ASSERT_EQ(gathered_vals.size(), comm.size());
        for (int i = 0; i < comm.size(); i++) {
            EXPECT_EQ(gathered_vals[i], i);
        }
    }
}

TEST(MPITest, all_gather_1)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int val = comm.rank() * 5;

    std::vector<int> all_values;
    comm.all_gather(val, all_values);

    EXPECT_EQ(all_values.size(), comm.size());
    for (int i = 0; i < comm.size(); i++)
        EXPECT_EQ(all_values[i], i * 5);
}

TEST(MPITest, all_gather_vec_1_proc)
{
    Communicator comm;
    if (comm.size() != 1)
        return;

    std::vector<int> vals = { 3, 2, 6 };
    std::vector<int> all_vals;
    comm.all_gather(vals, all_vals);
    EXPECT_EQ(all_vals.size(), 3);
    EXPECT_THAT(all_vals, ElementsAre(3, 2, 6));
}

TEST(MPITest, all_gather_vec_4_procs)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    std::vector<int> vals;
    if (comm.rank() == 0)
        vals = { 1, 3 };
    else if (comm.rank() == 1)
        vals = { 0, 2, 4 };
    else if (comm.rank() == 2)
        vals = { 5 };
    else if (comm.rank() == 3)
        vals = {};

    std::vector<int> all_vals;
    comm.all_gather(vals, all_vals);
    EXPECT_EQ(all_vals.size(), 6);
    EXPECT_THAT(all_vals, ElementsAre(1, 3, 0, 2, 4, 5));
}

TEST(MPITest, iall_gather)
{
    Communicator comm;
    int gather_val = comm.rank();
    std::vector<int> gathered_vals;
    auto req = comm.iall_gather(gather_val, gathered_vals);
    wait(req);
    ASSERT_EQ(gathered_vals.size(), comm.size());
    for (int i = 0; i < comm.size(); i++) {
        EXPECT_EQ(gathered_vals[i], i);
    }
}

TEST(MPITest, scatter)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    std::vector<int> vals;
    if (comm.rank() == 0) {
        vals.resize(comm.size());
        for (int i = 0; i < comm.size(); i++)
            vals[i] = (i + 1) * 5;
    }
    int number = -1;
    comm.scatter(vals, number, 0);

    EXPECT_EQ(number, (comm.rank() + 1) * 5);
}

TEST(MPITest, scatter_2)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    std::vector<int> vals;
    if (comm.rank() == 0) {
        vals.resize(comm.size());
        for (int i = 0; i < comm.size(); i++)
            vals[i] = (i + 1) * 5;
    }
    int number = -1;
    comm.scatter(vals.data(), number, 0);

    EXPECT_EQ(number, (comm.rank() + 1) * 5);
}

TEST(MPITest, scatter_n)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    std::vector<int> vals;
    if (comm.rank() == 0) {
        vals.resize(comm.size() * 2);
        for (int i = 0; i < comm.size(); i++) {
            vals[2 * i] = (i + 1) * 5;
            vals[2 * i + 1] = (i + 1) * 7;
        }
    }
    int number[2] = { -1, -1 };
    comm.scatter(vals, number, 2, 0);

    EXPECT_EQ(number[0], (comm.rank() + 1) * 5);
    EXPECT_EQ(number[1], (comm.rank() + 1) * 7);
}

TEST(MPITest, iscatter)
{
    Communicator comm;
    std::vector<int> send_vals;
    if (comm.rank() == 0) {
        send_vals.resize(comm.size());
        for (int i = 0; i < comm.size(); i++) {
            send_vals[i] = i * 10;
        }
    }
    int out_val = -1;
    auto req = comm.iscatter(send_vals, out_val, 0);
    wait(req);
    EXPECT_EQ(out_val, comm.rank() * 10);
}

TEST(MPITest, reduce_sum)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int n = comm.size();
    double loc_sum = (comm.rank() + 1) * 3;
    double glob_sum;
    comm.reduce(loc_sum, glob_sum, op::sum<>(), 0);

    if (comm.rank() == 0) {
        double gold = 3. * (n * (1 + n) / 2.);
        EXPECT_EQ(glob_sum, gold);
    }
}

TEST(MPITest, reduce_sum_arr)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int n = comm.size();
    std::vector<int> loc_sum(3);
    for (std::size_t i = 0; i < loc_sum.size(); i++)
        loc_sum[i] = (comm.rank() * loc_sum.size()) + i;
    std::vector<int> glob_sum;
    comm.reduce(loc_sum, glob_sum, op::sum<>(), 0);

    if (comm.rank() == 0) {
        EXPECT_EQ(glob_sum.size(), 3);
        for (int i = 0; i < 3; i++) {
            int gold = n * (2 * i + (3 * (n - 1))) / 2;
            EXPECT_EQ(glob_sum[i], gold);
        }
    }
}

TEST(MPITest, reduce_sum_in_place)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int n = comm.size();
    double loc_sum = (comm.rank() + 1) * 3;
    comm.reduce(loc_sum, op::sum<>(), 0);

    if (comm.rank() == 0) {
        double gold = 3. * (n * (1 + n) / 2.);
        EXPECT_EQ(loc_sum, gold);
    }
}

TEST(MPITest, reduce_sum_arr_in_place)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int n = comm.size();
    std::vector<int> loc_sum(3);
    for (std::size_t i = 0; i < loc_sum.size(); i++)
        loc_sum[i] = (comm.rank() * loc_sum.size()) + i;
    comm.reduce(loc_sum, op::sum<>(), 0);

    if (comm.rank() == 0) {
        EXPECT_EQ(loc_sum.size(), 3);
        for (int i = 0; i < 3; i++) {
            int gold = n * (2 * i + (3 * (n - 1))) / 2;
            EXPECT_EQ(loc_sum[i], gold);
        }
    }
}

TEST(MPITest, ireduce)
{
    Communicator comm;
    int reduce_val = 1;
    int reduced_sum = 0;
    auto req = comm.ireduce(reduce_val, reduced_sum, std::plus<int> {}, 0);
    wait(req);
    if (comm.rank() == 0) {
        EXPECT_EQ(reduced_sum, comm.size());
    }
}

TEST(MPITest, reduce_all_sum)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int n = comm.size();
    int loc_sum = (comm.rank() + 1) * 3;
    int glob_sum;
    comm.all_reduce(loc_sum, glob_sum, op::sum<>());
    comm.all_reduce(loc_sum, op::sum<>());

    int gold = 3 * (n * (1 + n) / 2);
    EXPECT_EQ(loc_sum, gold);
    EXPECT_EQ(glob_sum, gold);
}

TEST(MPITest, all_reduce_sum_arr)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int n = comm.size();
    std::vector<int> loc_sum = { (comm.rank() * 2) + 1, (comm.rank() * 2) + 2 };
    std::vector<int> glob_sum = { 0, 0 };
    comm.all_reduce(loc_sum, glob_sum, op::sum<>());

    int gold0 = n * n;
    int gold1 = n * (n + 1);
    EXPECT_EQ(glob_sum[0], gold0);
    EXPECT_EQ(glob_sum[1], gold1);
}

TEST(MPITest, reduce_all_prod)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc_prod = (comm.rank() + 1) * 3;
    int glob_prod;
    comm.all_reduce(loc_prod, glob_prod, op::prod<>());
    comm.all_reduce(loc_prod, op::prod<>());

    int gold = 1;
    for (int i = 1; i <= comm.size(); i++)
        gold *= 3 * i;

    EXPECT_EQ(loc_prod, gold);
    EXPECT_EQ(glob_prod, gold);
}

TEST(MPITest, reduce_all_min)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc = (comm.rank() + 1) * 3;
    int glob;
    comm.all_reduce(loc, glob, op::min<>());
    comm.all_reduce(loc, op::min<>());

    int gold = 3;
    EXPECT_EQ(loc, gold);
    EXPECT_EQ(glob, gold);
}

TEST(MPITest, reduce_all_max)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc = (comm.rank() + 1) * 3;
    int glob;
    comm.all_reduce(loc, glob, op::max<>());
    comm.all_reduce(loc, op::max<>());

    int gold = comm.size() * 3;
    EXPECT_EQ(loc, gold);
    EXPECT_EQ(glob, gold);
}

TEST(MPITest, reduce_all_logical_and)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    bool loc = false;
    bool glob;

    comm.all_reduce(loc, glob, op::logical_and<>());
    comm.all_reduce(loc, op::logical_and<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);

    loc = true;
    comm.all_reduce(loc, glob, op::logical_and<>());
    comm.all_reduce(loc, op::logical_and<>());
    EXPECT_TRUE(loc);
    EXPECT_TRUE(glob);

    if (comm.rank() == 0)
        loc = false;
    comm.all_reduce(loc, glob, op::logical_and<>());
    comm.all_reduce(loc, op::logical_and<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);
}

TEST(MPITest, reduce_all_logical_or)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    bool loc = false;
    bool glob;

    comm.all_reduce(loc, glob, op::logical_or<>());
    comm.all_reduce(loc, op::logical_or<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);

    loc = true;
    comm.all_reduce(loc, glob, op::logical_or<>());
    comm.all_reduce(loc, op::logical_or<>());
    EXPECT_TRUE(loc);
    EXPECT_TRUE(glob);

    if (comm.rank() != 0)
        loc = false;
    comm.all_reduce(loc, glob, op::logical_or<>());
    comm.all_reduce(loc, op::logical_or<>());
    EXPECT_TRUE(loc);
    EXPECT_TRUE(glob);
}

TEST(MPITest, reduce_all_logical_xor)
{
    Communicator comm;

    bool loc = false;
    bool glob;

    comm.all_reduce(loc, glob, op::logical_xor<>());
    comm.all_reduce(loc, op::logical_xor<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);

    loc = true;
    comm.all_reduce(loc, glob, op::logical_xor<>());
    comm.all_reduce(loc, op::logical_xor<>());
    if (comm.size() % 2 == 0) {
        EXPECT_FALSE(loc);
        EXPECT_FALSE(glob);
    }
    else {
        EXPECT_TRUE(loc);
        EXPECT_TRUE(glob);
    }
}

TEST(MPITest, reduce_all_land)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    bool loc = false;
    bool glob;

    comm.all_reduce(loc, glob, op::land<>());
    comm.all_reduce(loc, op::land<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);

    loc = true;
    comm.all_reduce(loc, glob, op::land<>());
    comm.all_reduce(loc, op::land<>());
    EXPECT_TRUE(loc);
    EXPECT_TRUE(glob);

    if (comm.rank() == 0)
        loc = false;
    comm.all_reduce(loc, glob, op::land<>());
    comm.all_reduce(loc, op::land<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);
}

TEST(MPITest, reduce_all_lor)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    bool loc = false;
    bool glob;

    comm.all_reduce(loc, glob, op::lor<>());
    comm.all_reduce(loc, op::lor<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);

    loc = true;
    comm.all_reduce(loc, glob, op::lor<>());
    comm.all_reduce(loc, op::lor<>());
    EXPECT_TRUE(loc);
    EXPECT_TRUE(glob);

    if (comm.rank() != 0)
        loc = false;
    comm.all_reduce(loc, glob, op::lor<>());
    comm.all_reduce(loc, op::lor<>());
    EXPECT_TRUE(loc);
    EXPECT_TRUE(glob);
}

TEST(MPITest, reduce_all_lxor)
{
    Communicator comm;

    bool loc = false;
    bool glob;

    comm.all_reduce(loc, glob, op::lxor<>());
    comm.all_reduce(loc, op::lxor<>());
    EXPECT_FALSE(loc);
    EXPECT_FALSE(glob);

    loc = true;
    comm.all_reduce(loc, glob, op::lxor<>());
    comm.all_reduce(loc, op::lxor<>());
    if (comm.size() % 2 == 0) {
        EXPECT_FALSE(loc);
        EXPECT_FALSE(glob);
    }
    else {
        EXPECT_TRUE(loc);
        EXPECT_TRUE(glob);
    }
}

TEST(MPITest, reduce_all_bitwise_and)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc = 0b1111;
    if (comm.rank() == 0)
        loc = 0b1101;
    int glob = 0;

    comm.all_reduce(loc, glob, op::bitwise_and<>());
    comm.all_reduce(loc, op::bitwise_and<>());
    EXPECT_EQ(loc, 0b1101);
    EXPECT_EQ(glob, 0b1101);
}

TEST(MPITest, reduce_all_band)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc = 0b1111;
    if (comm.rank() == 0)
        loc = 0b1101;
    int glob = 0;

    comm.all_reduce(loc, glob, op::band<>());
    comm.all_reduce(loc, op::band<>());
    EXPECT_EQ(loc, 0b1101);
    EXPECT_EQ(glob, 0b1101);
}

TEST(MPITest, reduce_all_bitwise_or)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc = 1 << comm.rank();
    int glob = 0;

    comm.all_reduce(loc, glob, op::bitwise_or<>());
    comm.all_reduce(loc, op::bitwise_or<>());
    int expected = (1 << comm.size()) - 1;
    EXPECT_EQ(loc, expected);
    EXPECT_EQ(glob, expected);
}

TEST(MPITest, reduce_all_bor)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc = 1 << comm.rank();
    int glob = 0;

    comm.all_reduce(loc, glob, op::bor<>());
    comm.all_reduce(loc, op::bor<>());
    int expected = (1 << comm.size()) - 1;
    EXPECT_EQ(loc, expected);
    EXPECT_EQ(glob, expected);
}

TEST(MPITest, reduce_all_bitwise_xor)
{
    Communicator comm;

    int loc = 1;
    int glob = 0;

    comm.all_reduce(loc, glob, op::bitwise_xor<>());
    comm.all_reduce(loc, op::bitwise_xor<>());
    int expected = (comm.size() % 2 == 0) ? 0 : 1;
    EXPECT_EQ(loc, expected);
    EXPECT_EQ(glob, expected);
}

TEST(MPITest, reduce_all_bxor)
{
    Communicator comm;

    int loc = 1;
    int glob = 0;

    comm.all_reduce(loc, glob, op::bxor<>());
    comm.all_reduce(loc, op::bxor<>());
    int expected = (comm.size() % 2 == 0) ? 0 : 1;
    EXPECT_EQ(loc, expected);
    EXPECT_EQ(glob, expected);
}

TEST(MPITest, all_reduce_sum_arr_in_place)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int n = comm.size();
    std::vector<int> loc_sum = { (comm.rank() * 2) + 1, (comm.rank() * 2) + 2 };
    comm.all_reduce(loc_sum, op::sum<>());

    int gold0 = n * n;
    int gold1 = n * (n + 1);
    EXPECT_EQ(loc_sum[0], gold0);
    EXPECT_EQ(loc_sum[1], gold1);
}

TEST(MPITest, iall_reduce_min)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    int loc = (comm.rank() + 1) * 3;
    int glob;
    auto rq1 = comm.iall_reduce(loc, glob, op::min<>());
    wait(rq1);

    int gold = 3;
    EXPECT_EQ(glob, gold);
}

TEST(MPITest, iprobe)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        for (int i = 1; i < comm.size(); i++) {
            int num = i * 5;
            comm.send(i, tag, num);
        }
    }
    else {
        int timeout = 3;
        while (timeout > 0) {
            if (comm.iprobe(0, tag)) {
                int val;
                comm.recv(0, tag, val);
                EXPECT_EQ(val, comm.rank() * 5);
                SUCCEED();
                return;
            }
            else
                usleep(10000);
        }
        FAIL();
    }
}

TEST(MPITest, iprobe_w_status)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        for (int i = 1; i < comm.size(); i++) {
            int num = i * 5;
            comm.send(i, tag, num);
        }
    }
    else {
        int timeout = 3;
        while (timeout > 0) {
            Status status;
            if (comm.iprobe(0, tag, status)) {
                EXPECT_EQ(status.source(), 0);
                int val;
                comm.recv(0, tag, val);
                EXPECT_EQ(val, comm.rank() * 5);
                return;
            }
            else
                usleep(10000);
        }
        FAIL();
    }
}

TEST(MPITest, mprobe_mrecv)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(2);
    if (comm.rank() == 0) {
        int val = 125;
        comm.send(1, tag, val);
    }
    else if (comm.rank() == 1) {
        auto [message, stat1] = comm.mprobe(0, tag);
        EXPECT_TRUE(message.is_valid());
        EXPECT_EQ(stat1.source(), 0);
        EXPECT_EQ(stat1.tag(), tag);
        EXPECT_EQ(stat1.count<int>(), 1);

        int val;
        auto stat2 = comm.mrecv(&val, 1, message);
        EXPECT_EQ(val, 125);
        EXPECT_EQ(stat2.source(), 0);
        EXPECT_EQ(stat2.tag(), tag);
        EXPECT_FALSE(message.is_valid());
    }
}

TEST(MPITest, mprobe_mrecv_empty_message)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(3);
    if (comm.rank() == 0)
        comm.send(1, tag);
    else if (comm.rank() == 1) {
        auto [message, stat1] = comm.mprobe(0, tag);
        EXPECT_TRUE(message.is_valid());
        auto stat2 = comm.mrecv(message);
        EXPECT_EQ(stat2.source(), 0);
        EXPECT_EQ(stat2.tag(), tag);
        EXPECT_FALSE(message.is_valid());
    }
}

TEST(MPITest, improbe_mrecv_vector_any_source)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(4);
    if (comm.rank() == 0) {
        int num_received = 0;
        for (int attempt = 0; num_received < comm.size() - 1 && attempt < 1000; ++attempt) {
            auto ret = comm.improbe(ANY_SOURCE, tag);
            if (!ret.has_value()) {
                usleep(10000);
                continue;
            }

            auto [message, stat1] = ret.value();
            auto source = stat1.source();
            EXPECT_EQ(stat1.tag(), tag);
            EXPECT_EQ(stat1.count<int>(), source);

            std::vector<int> values;
            auto stat2 = comm.mrecv(values, message, stat1);
            EXPECT_EQ(stat2.source(), source);
            EXPECT_EQ(stat2.tag(), tag);
            ASSERT_EQ(values.size(), source);
            for (std::size_t i = 0; i < values.size(); ++i)
                EXPECT_EQ(values[i], 10 * source + i);
            EXPECT_FALSE(message.is_valid());
            ++num_received;
        }
        EXPECT_EQ(num_received, comm.size() - 1);
    }
    else {
        std::vector<int> values(comm.rank());
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = 10 * comm.rank() + i;
        comm.send(0, tag, values);
    }
}

TEST(MPITest, mprobe_imrecv_empty_message)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(3);
    if (comm.rank() == 0)
        comm.send(1, tag);
    else if (comm.rank() == 1) {
        auto [message, stat1] = comm.mprobe(0, tag);
        EXPECT_TRUE(message.is_valid());
        auto req = comm.imrecv(message);
        auto stat2 = wait(req);
        EXPECT_EQ(stat2.source(), 0);
        EXPECT_EQ(stat2.tag(), tag);
        EXPECT_FALSE(message.is_valid());
    }
}

TEST(MPITest, isend_irecv_wait)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        for (int i = 1; i < comm.size(); i++) {
            int num = i * 5;
            auto req = comm.isend(i, tag, num);
            wait(req);
        }
    }
    else {
        int val;
        auto req = comm.irecv(0, tag, val);
        wait(req);
        EXPECT_EQ(val, comm.rank() * 5);
    }
}

TEST(MPITest, isend_irecv_wait_w_status)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        for (int i = 1; i < comm.size(); i++) {
            int num = i * 5;
            auto request = comm.isend(i, tag, num);
            Status status;
            wait(request, status);
        }
    }
    else {
        int val;
        auto request = comm.irecv(0, tag, val);
        Status status;
        wait(request, status);
        EXPECT_EQ(val, comm.rank() * 5);
        EXPECT_EQ(status.source(), 0);
        EXPECT_EQ(status.tag(), tag);
    }
}

TEST(MPITest, isend_irecv_waitall)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        int n = comm.size() - 1;
        std::vector<int> vals;
        vals.resize(n);
        std::vector<Request> reqs;
        reqs.resize(n);
        for (int i = 0; i < n; i++)
            reqs[i] = comm.irecv(i + 1, tag, vals[i]);
        wait_all(reqs);
        for (int i = 0; i < n; i++)
            EXPECT_EQ(vals[i], (i + 1) * 7);
    }
    else {
        int num = comm.rank() * 7;
        auto req = comm.isend(0, tag, num);
        wait(req);
    }
}

TEST(MPITest, isend_irecv_waitany)
{
    Communicator comm;
    if (comm.size() == 1)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        int n = comm.size() - 1;
        std::vector<int> vals;
        vals.resize(n);
        std::vector<Request> reqs;
        reqs.resize(n);
        for (int i = 0; i < n; i++)
            reqs[i] = comm.irecv(i + 1, tag, vals[i]);

        auto res = wait_any(reqs);
        EXPECT_EQ(vals[res.index], (res.index + 1) * 7);

        for (int i = 0; i < n; i++)
            if (i != res.index)
                wait(reqs[i]);
    }
    else {
        int num = comm.rank() * 7;
        auto req = comm.isend(0, tag, num);
        wait(req);
    }
}

TEST(MPITest, test_all)
{
    Communicator comm;
    if (comm.size() < 2)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        int n = comm.size() - 1;
        std::vector<int> vals(n);
        std::vector<Request> reqs(n);
        for (int i = 0; i < n; i++)
            reqs[i] = comm.irecv(i + 1, tag, vals[i]);

        while (!test_all(reqs))
            ;
    }
    else {
        int num = comm.rank() * 7;
        auto req = comm.isend(0, tag, num);
        while (!test(req))
            ;
    }
}

TEST(MPITest, test_any)
{
    Communicator comm;
    if (comm.size() < 2)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        int n = comm.size() - 1;
        std::vector<int> vals(n);
        std::vector<Request> reqs(n);
        for (int i = 0; i < n; i++)
            reqs[i] = comm.irecv(i + 1, tag, vals[i]);

        int timeout = 2;
        while (timeout > 0) {
            if (auto r = test_any(reqs)) {
                for (int i = 0; i < n; i++) {
                    if (i != r->index) {
                        wait(reqs[i]);
                    }
                }
                SUCCEED();
                return;
            }
            else {
                usleep(10000);
                timeout--;
            }
        }
        FAIL();
    }
    else {
        int num = comm.rank() * 7;
        auto req = comm.isend(0, tag, num);
        while (!test(req))
            ;
    }
}

TEST(MPITest, test_some)
{
    Communicator comm;
    if (comm.size() < 4)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        int n = comm.size() - 1;
        std::vector<int> vals(n);
        std::vector<Request> reqs(n);
        for (int i = 0; i < n; i++)
            reqs[i] = comm.irecv(i + 1, tag, vals[i]);

        std::vector<bool> finished(n, false);
        while (true) {
            std::vector<int> indices;
            if (test_some(reqs, indices)) {
                for (auto i : indices)
                    finished[i] = true;
            }
            else
                break;
        }

        EXPECT_THAT(finished, Each(IsTrue()));
    }
    else {
        int num = comm.rank() * 7;
        auto req = comm.isend(0, tag, num);
        while (!test(req))
            ;
    }
}

TEST(MPITest, wait_some)
{
    Communicator comm;
    if (comm.size() < 4)
        return;

    Tag tag(1);
    if (comm.rank() == 0) {
        int n = comm.size() - 1;
        std::vector<int> vals(n);
        std::vector<Request> reqs(n);
        for (int i = 0; i < n; i++)
            reqs[i] = comm.irecv(i + 1, tag, vals[i]);

        std::vector<bool> finished(n, false);
        while (true) {
            std::vector<int> indices;
            if (wait_some(reqs, indices)) {
                for (auto i : indices)
                    finished[i] = true;
            }
            else
                break;
        }

        EXPECT_THAT(finished, Each(IsTrue()));
    }
    else {
        int num = comm.rank() * 7;
        auto req = comm.isend(0, tag, num);
        while (!test(req))
            ;
    }

    comm.barrier();
}

TEST(MPITest, all_to_all_1)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    std::vector<int> in_vals(comm.size());
    for (std::size_t i = 0; i < in_vals.size(); i++)
        in_vals[i] = (10 * comm.rank()) + i;
    std::vector<int> out_vals;
    comm.all_to_all(in_vals, out_vals);

    for (std::size_t i = 0; i < out_vals.size(); i++)
        EXPECT_EQ(out_vals[i], (10 * i) + comm.rank());
}

TEST(MPITest, all_to_all_vec)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    std::vector<std::vector<int>> in_vals(comm.size());
    if (comm.rank() == 0)
        in_vals = { { 1, 2 }, { 2 }, { -10, -11 }, {} };
    else if (comm.rank() == 1)
        in_vals = { { 3 }, { 4 }, { -12, -13, -14 }, { 100 } };
    else if (comm.rank() == 2)
        in_vals = { { 4, 5, 6 }, { 6 }, { -15 }, {} };
    else if (comm.rank() == 3)
        in_vals = { { 7, 8, 9, 10 }, { 8 }, { -16, -17 }, { 200 } };

    std::vector<int> out;
    comm.all_to_all(in_vals, out);

    if (comm.rank() == 0) {
        EXPECT_THAT(out, ElementsAre(1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    }
    else if (comm.rank() == 1) {
        EXPECT_THAT(out, ElementsAre(2, 4, 6, 8));
    }
    else if (comm.rank() == 2) {
        EXPECT_THAT(out, ElementsAre(-10, -11, -12, -13, -14, -15, -16, -17));
    }
    else if (comm.rank() == 3) {
        EXPECT_THAT(out, ElementsAre(100, 200));
    }
}

TEST(MPITest, iall_to_all)
{
    Communicator comm;
    std::vector<int> send_vals(comm.size());
    for (int i = 0; i < comm.size(); i++) {
        send_vals[i] = comm.rank() * 10 + i;
    }
    std::vector<int> recv_vals;
    auto req = comm.iall_to_all(send_vals, recv_vals);
    wait(req);
    ASSERT_EQ(recv_vals.size(), comm.size());
    for (int i = 0; i < comm.size(); i++) {
        EXPECT_EQ(recv_vals[i], i * 10 + comm.rank());
    }
}

TEST(MPITest, split)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    auto world_rank = comm.rank();
    int color = comm.rank() % 2;
    auto new_comm = comm.split(color, comm.rank());

    EXPECT_EQ(new_comm.size(), 2);
    if (world_rank == 0) {
        EXPECT_EQ(new_comm.size(), 2);
        EXPECT_EQ(new_comm.rank(), 0);
    }
    else if (world_rank == 1) {
        EXPECT_EQ(new_comm.size(), 2);
        EXPECT_EQ(new_comm.rank(), 0);
    }
    else if (world_rank == 2) {
        EXPECT_EQ(new_comm.size(), 2);
        EXPECT_EQ(new_comm.rank(), 1);
    }
    else if (world_rank == 3) {
        EXPECT_EQ(new_comm.size(), 2);
        EXPECT_EQ(new_comm.rank(), 1);
    }
}

TEST(MPITest, scan_single)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    auto rank = comm.rank();
    std::vector<int> size = { 2, 3, 6, 4 };
    int offset = 0;
    comm.scan(size[rank], offset, op::sum<>());
    if (rank == 0) {
        EXPECT_EQ(offset, 2);
    }
    else if (rank == 1) {
        EXPECT_EQ(offset, 5);
    }
    else if (rank == 2) {
        EXPECT_EQ(offset, 11);
    }
    else if (rank == 3) {
        EXPECT_EQ(offset, 15);
    }
}

TEST(MPITest, scan_array)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    auto rank = comm.rank();
    std::vector<int> vals;
    if (rank == 0)
        vals = { 2, 3 };
    else if (rank == 1)
        vals = { 1, 5 };
    else if (rank == 2)
        vals = { 6, 9 };
    else if (rank == 3)
        vals = { 4, 7 };

    std::vector<int> sum(2, 0);
    comm.scan(vals, sum, op::sum<>());

    if (rank == 0) {
        EXPECT_THAT(sum, testing::ElementsAre(2, 3));
    }
    else if (rank == 1) {
        EXPECT_THAT(sum, testing::ElementsAre(3, 8));
    }
    else if (rank == 2) {
        EXPECT_THAT(sum, testing::ElementsAre(9, 17));
    }
    else if (rank == 3) {
        EXPECT_THAT(sum, testing::ElementsAre(13, 24));
    }
}

TEST(MPITest, iscan)
{
    Communicator comm;
    int scan_val = 1;
    int scanned_sum = 0;
    auto req = comm.iscan(scan_val, scanned_sum, std::plus<int> {});
    wait(req);
    EXPECT_EQ(scanned_sum, comm.rank() + 1);
}

TEST(MPITest, exscan_single)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    auto rank = comm.rank();
    std::vector<int> size = { 2, 3, 6, 4 };
    int offset = 0;
    comm.exscan(size[rank], offset, op::sum<>());
    if (rank == 0) {
        EXPECT_EQ(offset, 0);
    }
    else if (rank == 1) {
        EXPECT_EQ(offset, 2);
    }
    else if (rank == 2) {
        EXPECT_EQ(offset, 5);
    }
    else if (rank == 3) {
        EXPECT_EQ(offset, 11);
    }
}

TEST(MPITest, exscan_array)
{
    Communicator comm;
    if (comm.size() != 4)
        return;

    auto rank = comm.rank();
    std::vector<int> vals;
    if (rank == 0)
        vals = { 2, 3 };
    else if (rank == 1)
        vals = { 1, 5 };
    else if (rank == 2)
        vals = { 6, 9 };
    else if (rank == 3)
        vals = { 4, 7 };

    std::vector<int> sum(2, 0);
    comm.exscan(vals, sum, op::sum<>());

    if (rank == 0) {
        EXPECT_THAT(sum, testing::ElementsAre(0, 0));
    }
    else if (rank == 1) {
        EXPECT_THAT(sum, testing::ElementsAre(2, 3));
    }
    else if (rank == 2) {
        EXPECT_THAT(sum, testing::ElementsAre(3, 8));
    }
    else if (rank == 3) {
        EXPECT_THAT(sum, testing::ElementsAre(9, 17));
    }
}

TEST(MPITest, iexscan)
{
    Communicator comm;
    int exscan_val = 1;
    int exscanned_sum = 0;
    auto req = comm.iexscan(exscan_val, exscanned_sum, std::plus<int> {});
    wait(req);
    if (comm.rank() > 0) {
        EXPECT_EQ(exscanned_sum, comm.rank());
    }
}

//

TEST(MPITest, status)
{
    Status s;
    EXPECT_EQ(s.error(), 0);
    EXPECT_EQ(s.tag(), 0);
    EXPECT_EQ(s.source(), 0);
}

TEST(MPITest, probe)
{
    Communicator comm;
    if (comm.size() < 2)
        return;

    Tag tag(123);
    if (comm.rank() == 0) {
        int value = 42;
        comm.send(1, tag, value);
    }
    else if (comm.rank() == 1) {
        Status status = comm.probe(0, tag);
        EXPECT_EQ(status.source(), 0);
        EXPECT_EQ(status.tag(), tag);
        int value;
        comm.recv(0, tag, value);
        EXPECT_EQ(value, 42);
    }
}

TEST(MPITest, get_attr_predefined)
{
    Communicator comm;
    auto upper_bound = comm.attr<int>(tag_ub);
    ASSERT_TRUE(upper_bound.has_value());
    // See MPI standard, section 7.1.1.1 Tag values
    EXPECT_GE(upper_bound.value(), 32767);
}

TEST(MPITest, attributes)
{
    Communicator comm;

    auto k1 = Communicator::create_key();
    int my_value = 1234;
    comm.set_attr(k1, my_value);

    {
        auto existing_value = comm.attr<int>(k1);
        ASSERT_TRUE(existing_value.has_value());
        EXPECT_EQ(existing_value.value(), 1234);
    }

    comm.delete_attr(k1);
    {
        auto non_existing_value = comm.attr<int>(k1);
        ASSERT_FALSE(non_existing_value.has_value());
    }

    // dynamically allocated attribute
    {
        auto k2 = Communicator::create_key();

        auto * data = new double[3];
        data[0] = 1;
        data[1] = 2;
        data[2] = 3;

        comm.set_attr(k2, data);
        auto existing_value = comm.attr<double *>(k2);
        ASSERT_TRUE(existing_value.has_value());
        auto d = existing_value.value();
        EXPECT_DOUBLE_EQ(d[0], 1);
        EXPECT_DOUBLE_EQ(d[1], 2);
        EXPECT_DOUBLE_EQ(d[2], 3);

        delete[] data;
    }
}
