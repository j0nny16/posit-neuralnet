#ifndef ROUNDED_BOUNDED_HPP
#define ROUNDED_BOUNDED_HPP

// Rounds a double to a posit of up to 32 bits, or to one whose regime has at most `longest` bits: the b-posit of
// Jonnalagadda, Thotli and Gustafson (arXiv 2603.01615), who take 6. A standard posit has longest = bits-1.
// Rounded like the string of bits, as the posit standard wants it: to the nearest, ties to the even string, never to 0
// and never beyond the largest number. Needs nothing else of PositNN

// General headers
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace rounded {

struct BoundedPosit {
	int bits, longest, es;
	double smallest, largest;

	constexpr BoundedPosit(int const bits, int const longest, int const es) : bits(bits), longest(longest), es(es), smallest(0), largest(0) {
		int const most = longest<<es;
		int const spare = bits - 1 - longest - es;		// fraction bits next to the longest regime. Negative: exponent bits are missing
		smallest = (spare>=0) ? power(-most) * (1 + power(-spare)) : power((1<<-spare) - most);
		largest = (spare>=0) ? power(most-1) * (2 - power(-spare)) : power(most - (1<<-spare));
	}

	double round(double const x) const {
		if(x==0 || x!=x)
			return x;
		double const a = std::fabs(x);
		if(a<=smallest)
			return std::copysign(smallest, x);
		if(a>=largest)
			return std::copysign(largest, x);

		uint64_t u = std::bit_cast<uint64_t>(a);
		int const e = int(u>>52) - 1023, k = e>>es;
		int const regime = std::min(longest, (k>=0) ? k+2 : 1-k);
		int const fraction = bits - 1 - regime - es;
		if(fraction>0) {
			uint64_t const unit = uint64_t(1) << (52-fraction), rest = u & (unit-1);
			u -= rest;
			if(rest>unit/2 || (rest==unit/2 && (u & unit)))
				u += unit;
			return std::copysign(std::bit_cast<double>(u), x);
		}

		// No fraction, and `cut` bits of the exponent are missing
		int const cut = -fraction, low = e - (k<<es), rest = low & ((1<<cut) - 1);
		int kept = low>>cut;
		double const m = std::bit_cast<double>((u & ((uint64_t(1)<<52) - 1)) | uint64_t(1023)<<52);
		double const beyond = (cut>0) ? rest + (m-1) - (1<<(cut-1)) : m - 1.5;		// distance to the middle between two posits
		bool const odd = (cut==es) ? k<0 : kept & 1;									// the last bit of the string, maybe one of the regime
		if(beyond>0 || (beyond==0 && odd))
			kept++;
		return std::copysign(power((k<<es) + (kept<<cut)), x);
	}

private:
	static constexpr double power(int const e) { return std::bit_cast<double>(uint64_t(e+1023) << 52); }
};

} // namespace rounded

#endif /* ROUNDED_BOUNDED_HPP */
