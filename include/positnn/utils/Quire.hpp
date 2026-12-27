#ifndef QUIRE_HPP
#define QUIRE_HPP

// General headers
#include <universal/number/posit/posit.hpp>

// Namespaces
using namespace sw::universal;

// old standard
// using carry guard size = nbits-1
#if QUIRE_MODE==1

template <unsigned nbits, unsigned es>
using Quire = sw::universal::quire<sw::universal::posit<nbits, es>, nbits-2>;

// new standard
// using carry guard size = 31
#elif QUIRE_MODE==2

template <unsigned nbits, unsigned es>
using Quire = sw::universal::quire<sw::universal::posit<nbits, es>, 30>;

// not using quires
#else

template<unsigned nbits, unsigned es>
using Quire = sw::universal::posit<nbits, es>;

#endif /* QUIRE_MODE */

// Not using quires
#if !defined(QUIRE_MODE) || QUIRE_MODE==0

template<unsigned nbits, unsigned es>
inline posit<nbits, es> Quire_add(const posit<nbits, es>& lhs, const posit<nbits, es>& rhs) {
	return lhs+rhs;
}

template<unsigned nbits, unsigned es>
inline posit<nbits, es> Quire_mul(const posit<nbits, es>& lhs, const posit<nbits, es>& rhs) {
	return lhs*rhs;
}

// Result of a sum
template<unsigned nbits, unsigned es>
inline posit<nbits, es> to_posit(const posit<nbits, es>& sum) {
	return sum;
}

// Using quires
#else

// The exact product of two posits
template<unsigned nbits, unsigned es>
inline auto Quire_mul(const posit<nbits, es>& lhs, const posit<nbits, es>& rhs) {
	return quire_mul(lhs, rhs);
}

// The only rounding of a sum
template<unsigned nbits, unsigned es, unsigned capacity, typename LimbType>
inline posit<nbits, es> to_posit(const quire<posit<nbits, es>, capacity, LimbType>& sum) {
	return quire_resolve(sum);
}

#endif /* QUIRE_MODE */

#endif /* QUIRE_HPP */
