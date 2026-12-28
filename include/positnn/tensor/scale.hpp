#ifndef SCALE_HPP
#define SCALE_HPP

// One scale for a whole tensor, a power of two. A tensor with the exponent k stands for its elements times 2^k: the elements
// can be posits of 8 bits or less near 1, where these are most precise, whatever the size of the numbers they stand for.
//
// Layers use this after scale_tensors(). They then round every tensor of weights, activations and gradients once its scale is
// known: sums of products are exact as always, come out as a wider posit (Wide), and the scale is taken from these. Without
// scale_tensors() nothing here is called, and all exponents are 0.

// General headers
#include <cmath>
#include <type_traits>
#include <vector>
#include <universal/number/posit/posit.hpp>

// Custom headers
#include "StdTensor.hpp"
#include "../utils/arrays.hpp"
#include "../utils/parallel.hpp"

namespace scale {

// The root of the mean square of the elements comes as close to this as a power of two allows. The same as for the
// format posit8_1t in rounded/formats.hpp
constexpr double target = 0.6;

// Holds every value of T, and sums of products before their scale is known
template <typename T>
struct WideOf;
template <unsigned nbits, unsigned es, typename bt>
struct WideOf<sw::universal::posit<nbits, es, bt>> { using type = sw::universal::posit<(nbits<=8) ? 16 : 32, es>; };
template <typename T>
using Wide = typename WideOf<T>::type;

// The elements of x as wider posits, exactly
template <typename T>
StdTensor<Wide<T>> wide(StdTensor<T> const& x) {
	return StdTensor<Wide<T>>(x);
}

// x with another exponent: every element is rounded once
template <typename To, typename T>
StdTensor<To> with_exponent(StdTensor<T> const& x, int const exponent) {
	double const factor = std::ldexp(1.0, x.exponent() - exponent);
	StdTensor<To> y(x.shape());
	parallel_blocks(x.size(), arrays::block, 64, [&](size_t const begin, size_t const end) {
		size_t constexpr part = 1024;
		double v[part];
		for(size_t from=begin; from<end; from+=part) {
			size_t const n = std::min(part, end-from);
			arrays::convert(n, x.data()+from, v);
			for(size_t i=0; i<n; i++)
				v[i] *= factor;
			arrays::convert(n, v, y.data()+from);
		}
	});
	y.set_exponent(exponent);
	return y;
}

// x with the exponent 0
template <typename To, typename T>
StdTensor<To> plain(StdTensor<T> const& x) {
	return with_exponent<To>(x, 0);
}

// The exponent that brings the root of the mean square of the elements to the target
template <typename T>
int exponent_for(StdTensor<T> const& x) {
	// Fixed parts, so that the sum does not depend on the threads
	size_t constexpr part = 4096;
	size_t const size = x.size();
	std::vector<double> squares((size+part-1) / part);
	parallel_blocks(squares.size(), arrays::block/part, 1, [&](size_t const begin, size_t const end) {
		double v[part];
		for(size_t p=begin; p<end; p++) {
			size_t const n = std::min(part, size - p*part);
			arrays::convert(n, x.data() + p*part, v);
			double sum = 0;
			for(size_t i=0; i<n; i++)
				sum += v[i]*v[i];
			squares[p] = sum;
		}
	});
	double sum = 0;
	for(double const s : squares)
		sum += s;
	if(!(sum>0) || !std::isfinite(sum))			// nothing but zeros, or NaR
		return x.exponent();
	return x.exponent() + static_cast<int>(std::lround(std::log2(std::sqrt(sum/double(size)) / target)));
}

// x with the exponent that suits its elements
template <typename To, typename T>
StdTensor<To> scaled(StdTensor<T> const& x) {
	return with_exponent<To>(x, exponent_for(x));
}

// x as T. What is already in this type keeps its elements and its exponent, everything else gets an exponent that suits it
template <typename To, typename T>
StdTensor<To> normalized(StdTensor<T> const& x) {
	if constexpr(std::is_same_v<To, T>)
		return x;
	else
		return scaled<To>(x);
}

} // namespace scale

#endif /* SCALE_HPP */
