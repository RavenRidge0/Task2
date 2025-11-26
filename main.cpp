#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <execution>
#include <chrono>
#include <random>
#include <thread>
#include <iomanip>
#include <functional>
#include <cmath>
#include <string>
#include <barrier>

using DataType = long long;

class Timer {
public:
    using Clock = std::chrono::high_resolution_clock;

    template <typename Func>
    static double measure(Func func) {
        auto start = Clock::now();
        func();
        auto end = Clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }
};

std::vector<DataType> generate_data(size_t size) {
    std::vector<DataType> data(size);
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(1, 10);

    for (auto& val : data) {
        val = dist(gen);
    }
    return data;
}

void custom_parallel_inclusive_scan(std::vector<DataType>& data, int K) {
    size_t n = data.size();
    if (n == 0) return;
    if (K <= 1) {
        std::inclusive_scan(data.begin(), data.end(), data.begin());
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(K);

    std::vector<size_t> bounds(K + 1);
    size_t chunk_size = n / K;
    size_t remainder = n % K;

    size_t current = 0;
    for (int i = 0; i <= K; ++i) {
        bounds[i] = current;
        if (i < K) {
            current += chunk_size + (i < remainder ? 1 : 0);
        }
    }

    for (int i = 0; i < K; ++i) {
        threads.emplace_back([&data, start = bounds[i], end = bounds[i + 1]]() {
            std::inclusive_scan(data.begin() + start, data.begin() + end, data.begin() + start);
            });
    }

    for (auto& t : threads) {
        t.join();
    }
    threads.clear();

    std::vector<DataType> offsets(K, 0);


    DataType accumulation = 0;
    for (int i = 0; i < K - 1; ++i) {
        accumulation += data[bounds[i + 1] - 1];
        offsets[i + 1] = accumulation;
    }

    for (int i = 1; i < K; ++i) {
        threads.emplace_back([&data, offset = offsets[i], start = bounds[i], end = bounds[i + 1]]() {
            for (size_t j = start; j < end; ++j) {
                data[j] += offset;
            }
            });
    }

    for (auto& t : threads) {
        t.join();
    }
}

void run_experiments(size_t data_size) {
    std::cout << "\n==========================================================\n";
    std::cout << "Data Size: " << data_size << " elements\n";
    std::cout << "Hardware Threads (Concurrency): " << std::thread::hardware_concurrency() << "\n";
    std::cout << "==========================================================\n";

    auto input_data = generate_data(data_size);
    std::vector<DataType> working_data;
    double base_time = 0.0;

    {
        working_data = input_data;
        double time = Timer::measure([&]() {
            std::inclusive_scan(working_data.begin(), working_data.end(), working_data.begin());
            });
        base_time = time;
        std::cout << std::left << std::setw(40) << "std::inclusive_scan (no policy):"
            << std::fixed << std::setprecision(4) << time << " ms\n";
    }

    {
        working_data = input_data;
        double time_seq = Timer::measure([&]() {
            std::inclusive_scan(std::execution::seq, working_data.begin(), working_data.end(), working_data.begin());
            });
        std::cout << std::left << std::setw(40) << "std::inclusive_scan (seq):"
            << time_seq << " ms\n";

        working_data = input_data;
        double time_par = Timer::measure([&]() {
            std::inclusive_scan(std::execution::par, working_data.begin(), working_data.end(), working_data.begin());
            });
        std::cout << std::left << std::setw(40) << "std::inclusive_scan (par):"
            << time_par << " ms\n";

        working_data = input_data;
        double time_unseq = Timer::measure([&]() {
            std::inclusive_scan(std::execution::par_unseq, working_data.begin(), working_data.end(), working_data.begin());
            });
        std::cout << std::left << std::setw(40) << "std::inclusive_scan (par_unseq):"
            << time_unseq << " ms\n";
    }

    std::cout << "\n--- Custom Parallel Algorithm Analysis ---\n";
    std::cout << std::setw(10) << "K (Threads)" << std::setw(15) << "Time (ms)"
        << std::setw(20) << "Speedup (vs Seq)" << std::setw(20) << "Ratio (K/HW)" << "\n";
    std::cout << std::string(65, '-') << "\n";

    int best_k = 1;
    double best_time = 99999999.0;

    std::vector<int> k_values;
    int max_threads = std::thread::hardware_concurrency();
    for (int k = 1; k <= max_threads * 4; k = (k < 4 ? k + 1 : k * 2)) {
        if (k > data_size) break;
        k_values.push_back(k);
    }
    if (std::find(k_values.begin(), k_values.end(), max_threads) == k_values.end()) {
        k_values.push_back(max_threads);
        std::sort(k_values.begin(), k_values.end());
    }

    for (int k : k_values) {
        working_data = input_data;
        double time = Timer::measure([&]() {
            custom_parallel_inclusive_scan(working_data, k);
            });

        if (time < best_time) {
            best_time = time;
            best_k = k;
        }

        double speedup = base_time / time;
        double ratio = (double)k / max_threads;

        std::cout << std::setw(10) << k
            << std::setw(15) << time
            << std::setw(20) << speedup
            << std::setw(20) << std::setprecision(2) << ratio << "\n";
    }

    std::cout << "\nResults for Size " << data_size << ":\n";
    std::cout << "Best K: " << best_k << "\n";
    std::cout << "Best Time: " << best_time << " ms\n";
    std::cout << "Ratio (Best K / HW Threads): " << (double)best_k / max_threads << "\n";
    std::cout << "Theoretical Expectation: For memory-bound operations like scan, infinite scaling is not possible due to bandwidth saturation.\n";
}

int main() {
    std::vector<size_t> sizes = { 1'000'000, 10'000'000, 50'000'000 };

    std::cout << "Starting Benchmark (Release Mode Check Recommended)...\n";

    for (auto size : sizes) {
        run_experiments(size);
    }

    std::cout << "\nBenchmark finished.\n";
    return 0;
}