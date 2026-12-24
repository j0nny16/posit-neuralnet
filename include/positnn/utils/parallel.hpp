#ifndef PARALLEL_HPP
#define PARALLEL_HPP

// Loops over independent tasks on LL_THREADS threads.
//
// The threads stay alive from one loop to the next: a layer of a small network takes some 10 us, no more
// than it takes to start a thread. Every thread that runs loops (there are several with HL_THREADS) has
// threads of its own.

#ifdef LL_THREADS
	#if LL_THREADS>1
		#define USING_LL_THREADS
	#endif
#endif /* LL_THREADS */

// General headers
#include <algorithm>
#include <cstddef>
#include <type_traits>
#ifdef USING_LL_THREADS
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>
#endif /* USING_LL_THREADS */

#ifdef USING_LL_THREADS

class ThreadPool {
public:
	using Function = void (*)(void*, size_t);

	explicit ThreadPool(size_t const n_workers) {
		workers.reserve(n_workers);
		for(size_t t=0; t<n_workers; t++)
			workers.push_back(std::thread([this](){ work(); }));
	}

	ThreadPool(ThreadPool const&) = delete;
	ThreadPool& operator=(ThreadPool const&) = delete;

	~ThreadPool() {
		stop = true;
		wake();
		for(std::thread& t : workers)
			t.join();
	}

	// Calls function(context, i) for every i<n_tasks, on the workers and this thread. Returns when all are done
	void run(size_t const n_tasks, Function const _function, void* const _context) {
		function = _function;
		context = _context;
		tasks = n_tasks;
		next.store(0, std::memory_order_relaxed);
		busy.store(static_cast<uint32_t>(workers.size()), std::memory_order_relaxed);
		wake();

		take_tasks();

		for(uint32_t left = busy.load(std::memory_order_acquire); left!=0; )
			left = wait_for_change(busy, left);
	}

private:
	void wake() {
		loops.fetch_add(1, std::memory_order_release);
		loops.notify_all();
	}

	void take_tasks() {
		for(size_t i=next.fetch_add(1, std::memory_order_relaxed); i<tasks; i=next.fetch_add(1, std::memory_order_relaxed))
			function(context, i);
	}

	void work() {
		uint32_t seen = 0;

		while(true) {
			seen = wait_for_change(loops, seen);
			if(stop)
				return;

			take_tasks();

			if(busy.fetch_sub(1, std::memory_order_acq_rel) == 1)
				busy.notify_all();
		}
	}

	// Returns the first value that is not old. Stays awake for some 50 us, as the next loop usually follows
	// soon and to wake a thread takes long, then sleeps
	static uint32_t wait_for_change(std::atomic<uint32_t> const& value, uint32_t const old) {
		for(int i=0; i<1500; i++) {
			uint32_t const now = value.load(std::memory_order_acquire);
			if(now != old)
				return now;
#if defined(__x86_64__) || defined(__i386__)
			__builtin_ia32_pause();
#else
			std::this_thread::yield();
#endif
		}

		value.wait(old, std::memory_order_acquire);
		return value.load(std::memory_order_acquire);
	}

	std::vector<std::thread> workers;

	// The loop
	Function function = nullptr;
	void* context = nullptr;
	size_t tasks = 0;
	bool stop = false;

	// Written by all threads, each in its own cache line
	alignas(64) std::atomic<size_t> next{0};
	alignas(64) std::atomic<uint32_t> loops{0};		// number of loops started
	alignas(64) std::atomic<uint32_t> busy{0};		// workers that have not finished the loop
};

#endif /* USING_LL_THREADS */

// Number of threads that share a loop
constexpr size_t parallel_threads() {
#ifdef USING_LL_THREADS
	return LL_THREADS;
#else
	return 1;
#endif /* USING_LL_THREADS */
}

// Calls function(i) for every i<n_tasks. The tasks must not start loops themselves
template <typename Function>
void parallel_for(size_t const n_tasks, Function&& function) {
#ifdef USING_LL_THREADS
	if(n_tasks>1) {
		static thread_local ThreadPool pool(LL_THREADS-1);
		using F = std::remove_reference_t<Function>;
		pool.run(n_tasks, [](void* f, size_t i){ (*static_cast<F*>(f))(i); }, const_cast<void*>(static_cast<void const*>(&function)));
		return;
	}
#endif /* USING_LL_THREADS */

	for(size_t i=0; i<n_tasks; i++)
		function(i);
}

// Splits n elements in blocks of about the same size, and calls function(begin, end) for each.
// smallest is the number of elements that are worth a task of their own, block sizes are multiples of unit
// as long as there are enough elements
template <typename Function>
void parallel_blocks(size_t const n, size_t const smallest, size_t const unit, Function&& function) {
	size_t const threads = parallel_threads();
	size_t const worth = n / std::max<size_t>(smallest, 1);

	if(threads==1 || worth<2) {
		if(n>0)
			function(size_t(0), n);
		return;
	}

	// Several blocks per thread even out threads of different speed, if they still are of a good size
	size_t const units = n / unit;
	if(units >= 4*threads) {
		size_t const n_blocks = std::min(worth, 4*threads);
		size_t const size = ((n + n_blocks - 1) / n_blocks + unit - 1) / unit * unit;
		parallel_for((n + size - 1) / size, [&](size_t const i){ function(i*size, std::min(n, (i+1)*size)); });
	}
	else {
		size_t const n_blocks = std::min(worth, threads);
		parallel_for(n_blocks, [&](size_t const i){ function(i*n/n_blocks, (i+1)*n/n_blocks); });
	}
}

#endif /* PARALLEL_HPP */
