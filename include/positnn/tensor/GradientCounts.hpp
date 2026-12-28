#ifndef GRADIENTCOUNTS_HPP
#define GRADIENTCOUNTS_HPP

// How large the gradients of one backward pass are: how many lie in every octave. Posits neither become 0 nor overflow, so those that
// did not fit are the smallest or the largest number of their type. Layers add their gradients after Layer::observe_gradients().
// Zeros are left out: they are exact, for example behind ReLU

// General headers
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>

// Custom headers
#include "StdTensor.hpp"
#include "../utils/arrays.hpp"
#include "../utils/parallel.hpp"

class GradientCounts {
public:
	static constexpr int range = 128;			// octaves on both sides of 1, enough for posit<32,2>

	// The exponent of the largest posit. The smallest one has the same with a minus
	template <typename T>
	static constexpr int limit() {
		return int(T::nbits-2) << T::es;
	}

	void clear() {
		_at.fill(0);
		_numbers = 0;
	}

	template <typename T>
	void add(StdTensor<T> const& x) {
		static_assert(limit<T>() < range, "GradientCounts: this type has too many octaves");
		std::array<uint64_t, 2*range> all{};
		std::mutex mutex;
		parallel_blocks(x.size(), arrays::block, 64, [&](size_t const begin, size_t const end) {
			size_t constexpr part = 1024;
			double v[part];
			std::array<uint64_t, 2048> found{};		// by the exponent of a double
			for(size_t from=begin; from<end; from+=part) {
				size_t const n = std::min(part, end-from);
				arrays::convert(n, x.data()+from, v);
				for(size_t i=0; i<n; i++) {
					uint64_t bits;
					std::memcpy(&bits, &v[i], sizeof(bits));
					found[(bits >> 52) & 2047]++;
				}
			}
			std::lock_guard<std::mutex> lock(mutex);
			for(int e=-range; e<range; e++)			// 0 and NaR lie outside
				all[e+range] += found[e+1023];
		});

		std::lock_guard<std::mutex> lock(_mutex);
		for(size_t i=0; i<all.size(); i++) {
			_at[i] += all[i];
			_numbers += all[i];
		}
	}

	uint64_t at(int const exponent) const {
		return (exponent<-range || exponent>=range) ? 0 : _at[exponent+range];
	}

	uint64_t numbers() const { return _numbers; }

	// The shares of the numbers that are the smallest or the largest one of T, or beyond
	template <typename T>
	double smallest() const { return share(-range, -limit<T>()); }
	template <typename T>
	double largest() const { return share(limit<T>(), range-1); }

private:
	double share(int const from, int const to) const {
		uint64_t n = 0;
		for(int e=from; e<=to; e++)
			n += at(e);
		return _numbers ? double(n)/double(_numbers) : 0;
	}

	std::array<uint64_t, 2*range> _at{};
	uint64_t _numbers = 0;
	std::mutex _mutex;
};

#endif /* GRADIENTCOUNTS_HPP */
