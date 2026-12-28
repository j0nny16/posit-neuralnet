#ifndef DROPPED_HPP
#define DROPPED_HPP

// General headers
#include <random>

// Whether dropout sets the next number to zero: true with probability p.
// The same draws as std::bernoulli_distribution of GCC up to version 15, written out, because GCC 16 has another
// method: the same seed would give other zeros there, and so other weights after the training
inline bool dropped(std::minstd_rand0& generator, double const p) {
	double constexpr range = 2147483646;		// how many values the generator has
	double const low = double(generator() - std::minstd_rand0::min());
	double const high = double(generator() - std::minstd_rand0::min());
	return (low + high*range) / (range*range) < p;
}

#endif /* DROPPED_HPP */
