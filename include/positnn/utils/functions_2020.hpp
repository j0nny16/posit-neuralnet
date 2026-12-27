#ifndef FUNCTIONS_2020_HPP
#define FUNCTIONS_2020_HPP

// General headers
#include <cmath>
#include <universal/number/posit/posit.hpp>

// exp(), log(), log10() and pow() as in the posit library of 2020, which the thesis used: through a double. The current library rounds
// correctly and saturates. Here the argument of a large exponential gives NaR, since the inf of the double converts to it,
// and with posits of 32 bits a result next to a rounding boundary may be rounded twice.
namespace functions_2020 {

template <unsigned nbits, unsigned es>
inline sw::universal::posit<nbits, es> exp(sw::universal::posit<nbits, es> const& x) {
	using Posit = sw::universal::posit<nbits, es>;
	if(x.isnar())
		return x;

	double const d = std::exp(double(x));
	if(d == 0.0)
		return Posit(sw::universal::SpecificValue::minpos);

	Posit p;
	if(std::isinf(d))
		p.setnar();
	else
		p = d;
	return p;
}

template <unsigned nbits, unsigned es>
inline sw::universal::posit<nbits, es> log(sw::universal::posit<nbits, es> const& x) {
	return sw::universal::posit<nbits, es>(std::log(double(x)));
}

template <unsigned nbits, unsigned es>
inline sw::universal::posit<nbits, es> log10(sw::universal::posit<nbits, es> const& x) {
	return sw::universal::posit<nbits, es>(std::log10(double(x)));
}

template <unsigned nbits, unsigned es>
inline sw::universal::posit<nbits, es> pow(sw::universal::posit<nbits, es> const& x, sw::universal::posit<nbits, es> const& y) {
	return sw::universal::posit<nbits, es>(std::pow(double(x), double(y)));
}

// BackScale can compute its factors with other types
using std::log10;
using std::pow;

}

#endif /* FUNCTIONS_2020_HPP */
