#ifndef CHANNELS_HPP
#define CHANNELS_HPP

// The channels of a tensor x[samples, channels, pixels] for batch normalization, with the vector code of the
// posit library and LL_THREADS threads. Every operation is rounded as in the loops of BatchNorm2d.hpp, which
// remain for everything that has no vector code.

// General headers
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// Custom headers
#include "products.hpp"
#include "../utils/arrays.hpp"
#include "../utils/parallel.hpp"

namespace vectorized {

// Shape of the tensor: a run of `pixels` elements for every channel of every sample
struct Channels {
	size_t samples, channels, pixels;

	size_t terms() const { return samples*pixels; }		// of one channel
	size_t runs() const { return samples*channels; }
};

#if POSITNN_VECTORIZED && defined(QUIRE_MODE) && QUIRE_MODE!=0

// Copies the elements of channel c next to each other
template <typename Posit>
void gather(Channels const& C, size_t const c, Posit const* x, Posit* to) {
	for(size_t n=0; n<C.samples; n++)
		std::copy_n(x + (n*C.channels + c)*C.pixels, C.pixels, to + n*C.pixels);
}

// Calls function(c, run) for every channel c of every sample, where run is the index of its first element
template <typename Function>
void for_runs(Channels const& C, Function&& function) {
	parallel_blocks(C.runs(), arrays::block/(C.pixels+1) + 1, 1, [&](size_t const begin, size_t const end){
		for(size_t r=begin; r<end; r++)
			function(r%C.channels, r*C.pixels);
	});
}

// mean[c] = sum(x)/M and variance[c] = sum((x-mean[c])^2)/M
template <unsigned nbits, unsigned es>
void mean_variance(Channels const& C, posit<nbits, es> const* x, posit<nbits, es>* mean, posit<nbits, es>* variance) {
	size_t const M = C.terms();
	posit<nbits, es> const pM(M);

	parallel_blocks(C.channels, 20000/(M+1) + 1, 1, [&](size_t const begin, size_t const end){
		std::vector<posit<nbits, es>> a(M);
		for(size_t c=begin; c<end; c++) {
			gather(C, c, x, a.data());
			mean[c] = batch::fused_sum(M, a.data()) / pM;
			batch::sub(M, a.data(), mean[c], a.data());
			variance[c] = batch::fdp(M, a.data(), a.data()) / pM;
		}
	});
}

// y = (x - mean[c]) / stddev[c]
template <unsigned nbits, unsigned es>
void normalize(	Channels const& C, posit<nbits, es> const* x, posit<nbits, es> const* mean, posit<nbits, es> const* stddev,
				posit<nbits, es>* y	) {
	for_runs(C, [&](size_t const c, size_t const run){
		batch::sub(C.pixels, x+run, mean[c], y+run);
		batch::div(C.pixels, y+run, stddev[c], y+run);
	});
}

// y = y*gamma[c] + beta[c], rounded once
template <unsigned nbits, unsigned es>
void scale_shift(Channels const& C, posit<nbits, es> const* gamma, posit<nbits, es> const* beta, posit<nbits, es>* y) {
	for_runs(C, [&](size_t const c, size_t const run){
		batch::fma(C.pixels, y+run, gamma[c], beta[c], y+run);
	});
}

// sum_a[c] = sum(a) and sum_ab[c] = sum(a*b)
template <unsigned nbits, unsigned es>
void channel_sums(	Channels const& C, posit<nbits, es> const* a, posit<nbits, es> const* b,
					posit<nbits, es>* sum_a, posit<nbits, es>* sum_ab	) {
	size_t const M = C.terms();

	parallel_blocks(C.channels, 20000/(M+1) + 1, 1, [&](size_t const begin, size_t const end){
		std::vector<posit<nbits, es>> x(M), y(M);
		for(size_t c=begin; c<end; c++) {
			gather(C, c, a, x.data());
			gather(C, c, b, y.data());
			sum_a[c] = batch::fused_sum(M, x.data());
			sum_ab[c] = batch::fdp(M, x.data(), y.data());
		}
	});
}

// d = a*alpha + b*beta + gamma, rounded once, for up to 1024 elements. The products of posits with up to 16 bits are exact
// in double. If the sums are exact too, only the conversion to a posit rounds. If one of them is not, or not a number, the
// result is false and d is not written
template <unsigned nbits, unsigned es>
bool combine_exactly(size_t const n, posit<nbits, es> const* a, double const alpha, posit<nbits, es> const* b, double const beta, double const gamma, posit<nbits, es>* d) {
	static_assert(nbits <= 16);
	double x[1024], y[1024];
	batch::convert(n, a, x);
	batch::convert(n, b, y);
	uint64_t wrong = 0;
	for(size_t i=0; i<n; i++) {
		// the errors of both sums, as in Knuth's TwoSum: all bits are zero only if both sums are exact numbers
		double const p = x[i]*alpha, q = y[i]*beta;
		double const s = p+q, s_q = s-p, error_s = (p-(s-s_q)) + (q-s_q);
		double const t = s+gamma, t_g = t-s, error_t = (s-(t-t_g)) + (gamma-t_g);
		wrong |= std::bit_cast<uint64_t>(std::abs(error_s) + std::abs(error_t));
		x[i] = t;
	}
	if(wrong != 0)
		return false;
	batch::convert(n, x, d);
	return true;
}

// d = (a*alpha + b*beta[c] + gamma[c]) * factor[c], where the sum is rounded once and the product again
template <unsigned nbits, unsigned es>
void combine(	Channels const& C, posit<nbits, es> const* a, posit<nbits, es> const alpha, posit<nbits, es> const* b, posit<nbits, es> const* beta,
				posit<nbits, es> const* gamma, posit<nbits, es> const* factor, posit<nbits, es>* d	) {

	using Posit = posit<nbits, es>;
	size_t constexpr part = 1024;
	Offsets const columns = offsets(part, 1);

	// Products of one row, alpha and beta[c], with a column for every element: a and b
	for_runs(C, [&](size_t const c, size_t const run){
		Posit const row[2] = {alpha, beta[c]};
		ptrdiff_t const first = 0, both[2] = {0, 1}, other[2] = {0, static_cast<ptrdiff_t>(part)};
		std::vector<Posit> terms, addend;

		for(size_t from=0; from<C.pixels; from+=part) {
			size_t const count = std::min(part, C.pixels-from);
			Posit* const to = d+run+from;
			if constexpr(nbits <= 16) {
				if(combine_exactly(count, a+run+from, static_cast<double>(alpha), b+run+from, static_cast<double>(beta[c]), static_cast<double>(gamma[c]), to)) {
					batch::mul(count, to, factor[c], to);
					continue;
				}
			}
			if(terms.empty()) {
				terms.resize(2*part);
				addend.assign(part, gamma[c]);
			}
			std::copy_n(a+run+from, count, terms.data());
			std::copy_n(b+run+from, count, terms.data()+part);
			bool done = false;
#if POSIT_BATCH_AVX2
			if constexpr(batch::vectorizable<nbits, es, uint8_t>) {
				if(use_vectors<nbits, es>()) {
					double const numbers[2] = {static_cast<double>(alpha), static_cast<double>(beta[c])};
					batch::extent const range = batch::join(batch::extent_of(terms.data(), count), batch::extent_of(terms.data()+part, count));
					batch::multiply<nbits, es, uint8_t, double>(	{numbers, &first, both}, batch::extent_of(row, 2), 1,
																	{terms.data(), columns.data(), other}, range, count, 2, addend.data(),
																	{to, &first, 1}	);
					done = true;
				}
			}
#endif /* POSIT_BATCH_AVX2 */
			if(!done) {
				namespace portable = sw::universal::posit_portable;
				portable::values const x(row, 2), y(terms.data(), 2*part);
				portable::products<nbits, es, uint8_t> const p({y, columns.data(), other}, count, 2, addend.data());
				p.run({x, &first, both}, 0, 1, to, &first, 1);
			}
			batch::mul(count, to, factor[c], to);
		}
	});
}

#else

// Only declared: no code calls them

template <unsigned nbits, unsigned es>
void mean_variance(Channels const& C, posit<nbits, es> const* x, posit<nbits, es>* mean, posit<nbits, es>* variance);

template <unsigned nbits, unsigned es>
void normalize(Channels const& C, posit<nbits, es> const* x, posit<nbits, es> const* mean, posit<nbits, es> const* stddev, posit<nbits, es>* y);

template <unsigned nbits, unsigned es>
void scale_shift(Channels const& C, posit<nbits, es> const* gamma, posit<nbits, es> const* beta, posit<nbits, es>* y);

template <unsigned nbits, unsigned es>
void channel_sums(Channels const& C, posit<nbits, es> const* a, posit<nbits, es> const* b, posit<nbits, es>* sum_a, posit<nbits, es>* sum_ab);

template <unsigned nbits, unsigned es>
void combine(	Channels const& C, posit<nbits, es> const* a, posit<nbits, es> alpha, posit<nbits, es> const* b, posit<nbits, es> const* beta,
				posit<nbits, es> const* gamma, posit<nbits, es> const* factor, posit<nbits, es>* d	);

#endif

} // namespace vectorized

#endif /* CHANNELS_HPP */
