#ifndef ARRAYS_HPP
#define ARRAYS_HPP

// Operations on whole arrays, element by element. Arrays of posits use the vector code of the posit library
// if it has any (universal/number/posit/batch.hpp) and LL_THREADS threads. Every element is rounded as by
// the operator, so the results do not depend on how they are computed. POSITNN_VECTORIZED=0 turns it off.

#ifndef POSITNN_VECTORIZED
	#if __has_include(<universal/number/posit/batch.hpp>)
		#define POSITNN_VECTORIZED 1
	#else
		#define POSITNN_VECTORIZED 0
	#endif
#endif /* POSITNN_VECTORIZED */

// General headers
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <universal/number/posit/posit.hpp>
#if POSITNN_VECTORIZED
#include <universal/number/posit/batch.hpp>
#endif /* POSITNN_VECTORIZED */

// Custom headers
#include "parallel.hpp"

namespace arrays {

// Elements that are worth a task of their own: some 20 us of work
constexpr size_t block = 16384;

template <typename T>
struct is_posit_type : std::false_type { };

template <unsigned nbits, unsigned es, typename bt>
struct is_posit_type<sw::universal::posit<nbits, es, bt>> : std::true_type { };

// Posits whose encoding is a native integer
template <typename T>
constexpr bool is_native = false;

template <unsigned nbits, unsigned es, typename bt>
constexpr bool is_native<sw::universal::posit<nbits, es, bt>> =
	(nbits==8 || nbits==16 || nbits==32) && sizeof(sw::universal::posit<nbits, es, bt>)*8==nbits;

// Posits are ordered like their encodings, as signed integers
template <typename T>
using Encoding = std::conditional_t<sizeof(T)==1, signed char, std::conditional_t<sizeof(T)==2, short, int>>;

// A sequence of T(), which is zero for a number
template <typename T>
struct Zeros {
	using iterator_category = std::random_access_iterator_tag;
	using value_type = T;
	using difference_type = ptrdiff_t;
	using pointer = T const*;
	using reference = T;

	ptrdiff_t i = 0;

	T operator*() const { return T(); }
	Zeros& operator++() { i++; return *this; }
	Zeros operator++(int) { Zeros const old = *this; i++; return old; }
	Zeros& operator+=(ptrdiff_t const n) { i += n; return *this; }
	ptrdiff_t operator-(Zeros const& other) const { return i-other.i; }
	bool operator==(Zeros const& other) const { return i==other.i; }
	bool operator!=(Zeros const& other) const { return i!=other.i; }
};

// The same as std::vector<T>(n), but ten times as fast for posits of 8 bits with GCC, which sees that it can
// clear the memory as a whole
template <typename T>
std::vector<T> zeros(size_t const n) {
	return std::vector<T>(Zeros<T>{0}, Zeros<T>{static_cast<ptrdiff_t>(n)});
}

struct Add {
	template <typename T>
	static T scalar(T const& a, T const& b) { return a+b; }
#if POSITNN_VECTORIZED
	template <typename T, typename Operand>
	static void vector(size_t const n, T const* a, Operand const& b, T* c) { sw::universal::posit_batch::add(n, a, b, c); }
#endif /* POSITNN_VECTORIZED */
};

struct Subtract {
	template <typename T>
	static T scalar(T const& a, T const& b) { return a-b; }
#if POSITNN_VECTORIZED
	template <typename T, typename Operand>
	static void vector(size_t const n, T const* a, Operand const& b, T* c) { sw::universal::posit_batch::sub(n, a, b, c); }
#endif /* POSITNN_VECTORIZED */
};

struct Multiply {
	template <typename T>
	static T scalar(T const& a, T const& b) { return a*b; }
#if POSITNN_VECTORIZED
	template <typename T, typename Operand>
	static void vector(size_t const n, T const* a, Operand const& b, T* c) { sw::universal::posit_batch::mul(n, a, b, c); }
#endif /* POSITNN_VECTORIZED */
};

struct Divide {
	template <typename T>
	static T scalar(T const& a, T const& b) { return a/b; }
#if POSITNN_VECTORIZED
	template <typename T, typename Operand>
	static void vector(size_t const n, T const* a, Operand const& b, T* c) { sw::universal::posit_batch::div(n, a, b, c); }
#endif /* POSITNN_VECTORIZED */
};

// c[i] = a[i] op b[i]
template <typename Operation, typename T>
void binary(size_t const n, T const* a, T const* b, T* c) {
#if POSITNN_VECTORIZED
	if constexpr(is_posit_type<T>::value) {
		parallel_blocks(n, block, 64, [&](size_t const begin, size_t const end){
			Operation::vector(end-begin, a+begin, b+begin, c+begin);
		});
		return;
	}
#endif /* POSITNN_VECTORIZED */
	for(size_t i=0; i<n; i++)
		c[i] = Operation::scalar(a[i], b[i]);
}

// c[i] = a[i] op b
template <typename Operation, typename T>
void binary_value(size_t const n, T const* a, T const b, T* c) {
#if POSITNN_VECTORIZED
	if constexpr(is_posit_type<T>::value) {
		parallel_blocks(n, block, 64, [&](size_t const begin, size_t const end){
			Operation::vector(end-begin, a+begin, b, c+begin);
		});
		return;
	}
#endif /* POSITNN_VECTORIZED */
	for(size_t i=0; i<n; i++)
		c[i] = Operation::scalar(a[i], b);
}

// b[i] = sqrt(a[i])
template <typename T>
void square_root(size_t const n, T const* a, T* b) {
#if POSITNN_VECTORIZED
	if constexpr(is_posit_type<T>::value) {
		parallel_blocks(n, block, 64, [&](size_t const begin, size_t const end){
			sw::universal::posit_batch::sqrt(end-begin, a+begin, b+begin);
		});
		return;
	}
#endif /* POSITNN_VECTORIZED */
	using std::sqrt;
	for(size_t i=0; i<n; i++)
		b[i] = sqrt(a[i]);
}

// a[i] = a[i] op b[i % size]
template <typename Operation, typename T>
void update(size_t const n, T* a, size_t const size, T const* b) {
	if(n == 0)
		return;
	if(size == 0)
		throw std::invalid_argument("[arrays::update] second operand is empty");

	if(size == 1)
		binary_value<Operation>(n, a, b[0], a);
	else
		for(size_t begin=0; begin<n; begin+=size)
			binary<Operation>(std::min(size, n-begin), a+begin, b, a+begin);
}

// b[i] = To(a[i])
template <typename From, typename To>
void convert(size_t const n, From const* a, To* b) {
#if POSITNN_VECTORIZED
	if constexpr(is_posit_type<From>::value || is_posit_type<To>::value) {
		parallel_blocks(n, block, 64, [&](size_t const begin, size_t const end){
			sw::universal::posit_batch::convert(end-begin, a+begin, b+begin);
		});
		return;
	}
#endif /* POSITNN_VECTORIZED */
	for(size_t i=0; i<n; i++)
		b[i] = To(a[i]);
}

// c[i] = a[i]*alpha + b[i], rounded once
template <typename T>
void multiply_add(size_t const n, T const* a, T const alpha, T const* b, T* c) {
#if POSITNN_VECTORIZED
	parallel_blocks(n, block, 64, [&](size_t const begin, size_t const end){
		sw::universal::posit_batch::fma(end-begin, a+begin, alpha, b+begin, c+begin);
	});
#else
	for(size_t i=0; i<n; i++)
		c[i] = fma(a[i], alpha, b[i]);
#endif /* POSITNN_VECTORIZED */
}

// c[i] = a[i]*alpha + b[i]*beta, rounded once
template <typename T>
void multiply_add(size_t const n, T const* a, T const alpha, T const* b, T const beta, T* c) {
#if POSITNN_VECTORIZED
	parallel_blocks(n, block, 64, [&](size_t const begin, size_t const end){
		sw::universal::posit_batch::fmma(end-begin, a+begin, alpha, b+begin, beta, c+begin);
	});
#else
	for(size_t i=0; i<n; i++)
		c[i] = fmma(a[i], alpha, b[i], beta);
#endif /* POSITNN_VECTORIZED */
}

template <typename T>
inline Encoding<T> encoding(T const& p) {
	Encoding<T> e;
	std::memcpy(&e, &p, sizeof(e));
	return e;
}

// Sets every x[i] that is not positive to zero, and notes which
template <typename T>
void rectify(size_t const n, T* x, unsigned char* zero) {
	if constexpr(is_native<T>) {
		parallel_blocks(n, 4*block, 64, [&](size_t const begin, size_t const end){
			for(size_t i=begin; i<end; i++) {
				Encoding<T> const e = encoding(x[i]);
				Encoding<T> const positive = (e>0) ? e : Encoding<T>(0);
				std::memcpy(static_cast<void*>(x+i), &positive, sizeof(e));
				zero[i] = (e<=0);
			}
		});
	}
	else {
		for(size_t i=0; i<n; i++) {
			zero[i] = (x[i].isneg() || x[i].iszero());
			if(zero[i])
				x[i].setzero();
		}
	}
}

// Notes which x[i] are not positive: NaR is among them, as for isneg()
template <typename T>
void note_negative(size_t const n, T const* x, unsigned char* negative) {
	if constexpr(is_native<T>) {
		parallel_blocks(n, 4*block, 64, [&](size_t const begin, size_t const end){
			for(size_t i=begin; i<end; i++)
				negative[i] = (encoding(x[i])<=0);
		});
	}
	else {
		for(size_t i=0; i<n; i++)
			negative[i] = (x[i].isneg() || x[i].iszero());
	}
}

// x[i] = x[i]*factor where chosen[i] is true
template <typename T>
void multiply_where(size_t const n, T* x, T const factor, unsigned char const* chosen) {
#if POSITNN_VECTORIZED
	if constexpr(is_native<T>) {
		parallel_blocks(n, block, 64, [&](size_t const begin, size_t const end){
			size_t constexpr part = 1024;
			T products[part];
			for(size_t from=begin; from<end; from+=part) {
				size_t const count = std::min(part, end-from);
				T* const here = x+from;
				unsigned char const* const which = chosen+from;
				sw::universal::posit_batch::mul(count, here, factor, products);
				for(size_t i=0; i<count; i++) {
					Encoding<T> const e = (which[i]) ? encoding(products[i]) : encoding(here[i]);
					std::memcpy(static_cast<void*>(here+i), &e, sizeof(e));
				}
			}
		});
		return;
	}
#endif /* POSITNN_VECTORIZED */
	for(size_t i=0; i<n; i++)
		if(chosen[i])
			x[i] *= factor;
}

// Sets every x[i] to zero where zero[i] is true
template <typename T>
void clear_where(size_t const n, T* x, unsigned char const* zero) {
	if constexpr(is_native<T>) {
		parallel_blocks(n, 4*block, 64, [&](size_t const begin, size_t const end){
			for(size_t i=begin; i<end; i++) {
				Encoding<T> const e = encoding(x[i]);
				Encoding<T> const rest = (zero[i]) ? Encoding<T>(0) : e;
				std::memcpy(static_cast<void*>(x+i), &rest, sizeof(e));
			}
		});
	}
	else {
		for(size_t i=0; i<n; i++)
			if(zero[i])
				x[i].setzero();
	}
}

} // namespace arrays

#endif /* ARRAYS_HPP */
