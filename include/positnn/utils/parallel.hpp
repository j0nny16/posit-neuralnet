#ifndef PARALLEL_HPP
#define PARALLEL_HPP

// Loops over independent tasks on LL_THREADS threads, or on fewer after set_parallel_threads().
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
#include <memory>
#include <thread>
#include <vector>
#endif /* USING_LL_THREADS */

#ifdef USING_LL_THREADS

inline std::atomic<size_t> chosen_threads{LL_THREADS};

#endif /* USING_LL_THREADS */

// Number of threads that share a loop
inline size_t parallel_threads() {
#ifdef USING_LL_THREADS
	return chosen_threads.load(std::memory_order_relaxed);
#else
	return 1;
#endif /* USING_LL_THREADS */
}

// Lets the loops use n threads from now on, from 1 to LL_THREADS. The results do not depend on it
inline void set_parallel_threads([[maybe_unused]] size_t const n) {
#ifdef USING_LL_THREADS
	chosen_threads.store(std::clamp<size_t>(n, 1, LL_THREADS), std::memory_order_relaxed);
#endif /* USING_LL_THREADS */
}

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
		stop.store(true, std::memory_order_relaxed);
		wake();
		for(std::thread& t : workers)
			t.join();
	}

	size_t size() const { return workers.size(); }

	// Calls function(context, i) for every i<n_tasks, on the workers and this thread. Returns when all are done.
	// It waits for the tasks and not for the workers: one that still sleeps holds up nobody
	void run(size_t const n_tasks, Function const _function, void* const _context) {
		function.store(_function, std::memory_order_relaxed);
		context.store(_context, std::memory_order_relaxed);
		tasks.store(static_cast<uint32_t>(n_tasks), std::memory_order_relaxed);
		unfinished.store(static_cast<uint32_t>(n_tasks), std::memory_order_relaxed);

		uint64_t const loop = (open.load(std::memory_order_relaxed) >> 32) + 1;
		open.store((loop << 32) | n_tasks, std::memory_order_release);
		wake();

		take_tasks();

		for(uint32_t left = unfinished.load(std::memory_order_acquire); left!=0; )
			left = wait_for_change(unfinished, left);
	}

private:
	void wake() {
		loops.fetch_add(1, std::memory_order_release);
		loops.notify_all();
	}

	void take_tasks() {
		uint64_t now = open.load(std::memory_order_acquire);
		uint64_t const loop = now >> 32;

		// A thread may be so late that these belong to a later loop already. Then this one has no open tasks, and
		// the exchange below, which compares the number of the loop too, does not succeed
		Function const f = function.load(std::memory_order_relaxed);
		void* const c = context.load(std::memory_order_relaxed);
		uint32_t const n = tasks.load(std::memory_order_relaxed);

		uint32_t finished = 0;
		while((now >> 32)==loop && static_cast<uint32_t>(now)!=0) {
			if(open.compare_exchange_weak(now, now-1, std::memory_order_acq_rel, std::memory_order_acquire)) {
				f(c, n-static_cast<uint32_t>(now));
				finished++;
				now = open.load(std::memory_order_acquire);
			}
		}

		if(finished!=0 && unfinished.fetch_sub(finished, std::memory_order_acq_rel)==finished)
			unfinished.notify_all();
	}

	void work() {
		uint32_t seen = 0;

		while(true) {
			seen = wait_for_change(loops, seen);
			if(stop.load(std::memory_order_relaxed))
				return;

			take_tasks();
		}
	}

	// Returns the first value that is not old. Stays awake for about a millisecond if every thread can have a
	// processor, as the next loop usually follows soon and to wake a thread takes long, then sleeps
	static uint32_t wait_for_change(std::atomic<uint32_t> const& value, uint32_t const old) {
#ifdef HL_THREADS
		size_t constexpr pools = HL_THREADS;
#else
		size_t constexpr pools = 1;
#endif /* HL_THREADS */
		static size_t const processors = std::thread::hardware_concurrency();
		int const patience = (parallel_threads()*pools <= processors) ? 30000 : 100;

		for(int i=0; i<patience; i++) {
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
	std::atomic<Function> function{nullptr};
	std::atomic<void*> context{nullptr};
	std::atomic<uint32_t> tasks{0};
	std::atomic<bool> stop{false};

	// Written by all threads, each in its own cache line
	alignas(64) std::atomic<uint64_t> open{0};			// number of the loop, and below it the tasks nobody has taken
	alignas(64) std::atomic<uint32_t> loops{0};			// changes with every loop
	alignas(64) std::atomic<uint32_t> unfinished{0};	// tasks of the loop that are not finished
};

// The pool of the calling thread, the same one for all of its loops
inline ThreadPool& thread_pool() {
	static thread_local std::unique_ptr<ThreadPool> pool;
	if(!pool || pool->size()!=parallel_threads()-1) {
		pool.reset();
		pool.reset(new ThreadPool(parallel_threads()-1));
	}
	return *pool;
}

#endif /* USING_LL_THREADS */

// Calls function(i) for every i<n_tasks. The tasks must not start loops themselves
template <typename Function>
void parallel_for(size_t const n_tasks, Function&& function) {
#ifdef USING_LL_THREADS
	if(n_tasks>1 && parallel_threads()>1) {
		using F = std::remove_reference_t<Function>;
		thread_pool().run(n_tasks, [](void* f, size_t i){ (*static_cast<F*>(f))(i); }, const_cast<void*>(static_cast<void const*>(&function)));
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
